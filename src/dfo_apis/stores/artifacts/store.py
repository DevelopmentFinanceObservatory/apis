"""Content-addressed GCS storage for artefacts.

The digest is the identity and the inventory location names the object: the digest, or
`<digest>#r<renewal>`. Writes are create-only, so a 412 means the name has the same bytes. `get()`
rehashes before returning. Synchronous: async callers use `asyncio.to_thread()`.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import sys
import threading
import time
import uuid
from collections.abc import Callable, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from google.api_core.exceptions import NotFound, PreconditionFailed
from google.cloud import storage
from google.cloud.storage import fileio
from google.cloud.storage.retry import DEFAULT_RETRY

from dfo_apis.stores.artifacts.errors import (
    ArtifactCopyMismatchError,
    ArtifactIntegrityError,
    ArtifactLocationDriftError,
    ArtifactNotFoundError,
    ArtifactStoreError,
    ArtifactWriteError,
)
from dfo_apis.stores.artifacts.inventory import ArtifactLocation, InventoryBatch, InventoryEntry
from dfo_apis.stores.artifacts.named import GcsNamedCopies, GcsNamedObjects
from dfo_apis.stores.artifacts.signing import (
    SIGNED_URL_REUSE_WINDOW,
    SignedMethod,
    emulator_host,
    sign_get_url,
)
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.clock import Clock, utc_now
from dfo_apis.stores.dataset_records.snapshot import working_tier_expired
from dfo_data_tools.platform.telemetry.timings import count

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

    from dfo_apis.stores.artifacts.inventory import ArtifactInventory

_CACHE_CONTROL = "private, max-age=31536000, immutable"
"""Safe since the bytes behind a name never change. Set on staging blobs too, as a copy keeps it."""

SPILL_THRESHOLD_BYTES = 16 * 1024 * 1024
"""Buffer limit and resumable chunk size, a multiple of the required 256 KiB."""

_RENEWAL_ATTEMPTS = 3
"""A taken renewal name past retention uses up one attempt; one within it is adopted."""

_STAGING_PREFIX = "staging/"
"""Runtime identities cannot delete, so the working bucket's 1-day lifecycle rule removes staged
objects. `list` excludes them.
"""


class Tier(StrEnum):
    """The two buckets this deployment writes artefacts to.
    `dev-fin-observatory-datasets-working` (`working`) has a 31-day age-based deletion rule.
    `dev-fin-observatory-datasets-pinned` (`pinned`) has 90-day soft-delete retention
    and no expiry rule. Both use uniform bucket-level access without per-object ACLs.
    """

    working = "working"
    pinned = "pinned"


@dataclass(frozen=True)
class StoredArtifact:
    """`deduplicated` marks bytes another write already stored."""

    digest: str
    tier: Tier
    bucket: str
    object_name: str
    size_bytes: int
    deduplicated: bool


class ArtifactSink(Protocol):
    """Write target of `open_put()`. `result()` raises `RuntimeError` before a successful exit."""

    def write(self, data: bytes, /) -> int: ...

    def tell(self) -> int: ...

    def flush(self) -> None: ...

    def readable(self) -> bool: ...

    def writable(self) -> bool: ...

    def seekable(self) -> bool: ...

    @property
    def closed(self) -> bool: ...

    def result(self) -> StoredArtifact: ...


# So one 503 does not lose the answer and a down bucket answers in about 10 s, inside a work permit.
_EXISTS_ATTEMPT_SECONDS = 5.0
_EXISTS_DEADLINE_SECONDS = 5.0


@dataclass(frozen=True)
class CopyBounds:
    """`copy_blob`'s `timeout` and retry deadline. A copy between the tiers rewrites metadata only."""

    connect: float = 10.0
    read: float = 30.0
    retry_deadline: float = 30.0


DEFAULT_COPY_BOUNDS = CopyBounds()


class ArtifactStore(Protocol):
    def put(self, data: bytes, *, tier: Tier) -> StoredArtifact:
        """Write `data`, deduplicating and renewing past retention.

        Raises `ArtifactWriteError`, `ArtifactInventoryError` or `ArtifactRecordConflictError`.
        """
        ...

    def open_put(self, *, tier: Tier) -> AbstractContextManager[ArtifactSink]:
        """Stream into a sink, with `put()`'s deduplication and errors. Call `result()` after exit."""
        ...

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes:
        """Fetch and verify. Raises `ArtifactNotFoundError`, `ArtifactLocationDriftError` or
        `ArtifactIntegrityError`.
        """
        ...

    def location(self, digest: str, *, tier: Tier) -> ArtifactLocation | None:
        """The inventory's location, or None. The object may already be deleted by retention.

        Raises `ArtifactInventoryError`.
        """
        ...

    def signed_location_url(
        self,
        digest: str,
        *,
        tier: Tier,
        bucket: str,
        object_name: str,
        ttl: timedelta,
        response_type: str,
        response_disposition: str,
        method: SignedMethod = "GET",
    ) -> str:
        """Sign a URL for a location the caller read.

        Raises `ArtifactLocationDriftError`, `ArtifactSigningError`, or `ValueError` outside the TTL
        bounds.
        """
        ...

    def exists(self, digest: str, *, tier: Tier) -> bool:
        """Reads the bucket, not the inventory."""
        ...

    def copy(
        self,
        digest: str,
        *,
        from_tier: Tier,
        to_tier: Tier,
        source: tuple[str, str] | None = None,
    ) -> StoredArtifact:
        """Raises `ArtifactNotFoundError` for an absent source, else `ArtifactWriteError`."""
        ...

    def list(self, *, tier: Tier) -> frozenset[str]:
        """Object names from the bucket itself, excluding staging."""
        ...

    def deferred(self, batch: InventoryBatch) -> ArtifactStore:
        """A view whose writes add their inventory rows to `batch`.

        Until the caller writes them, the bytes are stored but not inventoried.
        """
        ...


@runtime_checkable
class RenewingArtifactStore(Protocol):
    """A store that can renew a working-tier object server-side."""

    def renew(
        self, digest: str, *, size_bytes: int, within: timedelta = timedelta(0)
    ) -> StoredArtifact:
        """Renew the working location by a server-side copy, if it ends retention within `within`.

        Raises `ArtifactNotFoundError`, `ArtifactLocationDriftError`, `ArtifactCopyMismatchError`,
        `ArtifactWriteError` or `ArtifactInventoryError`.
        """
        ...

    def renewing(self, *, within: timedelta) -> ArtifactStore:
        """A view that treats working-tier bytes as past retention `within` early."""
        ...


class _HashingSink(io.RawIOBase):
    """Hashes writes and spills past `SPILL_THRESHOLD_BYTES` to a staging upload.

    Staging stays in the working bucket to avoid the pinned tier's 90-day soft delete.
    """

    def __init__(
        self,
        *,
        client: storage.Client,
        staging_bucket_name: str,
        target_bucket_name: str,
        tier: Tier,
        inventory: ArtifactInventory,
        batch: InventoryBatch | None,
        now: Clock,
    ) -> None:
        super().__init__()
        self._client = client
        self._staging_bucket_name = staging_bucket_name
        self._target_bucket_name = target_bucket_name
        self._tier = tier
        self._inventory = inventory
        self._batch = batch
        self._now = now
        self._hasher = hashlib.sha256()
        self._buffer = bytearray()
        self._bytes_written = 0
        self._staging_object_name: str | None = None
        self._staging_writer: fileio.BlobWriter | None = None
        self._result: StoredArtifact | None = None

    def writable(self) -> bool:
        return True

    def write(self, data: ReadableBuffer, /) -> int:
        self._checkClosed()
        # A memoryview supplies `len()`, which `ReadableBuffer` lacks.
        view = memoryview(data)
        self._hasher.update(view)
        length = len(view)
        self._bytes_written += length
        if self._staging_writer is None:
            self._buffer += view
            if len(self._buffer) >= SPILL_THRESHOLD_BYTES:
                self._spill()
        else:
            self._staging_writer.write(view)
        return length

    def tell(self) -> int:
        return self._bytes_written

    def flush(self) -> None:
        # BlobWriter.flush() raises without ignore_flush=True.
        pass

    def result(self) -> StoredArtifact:
        if self._result is None:
            raise RuntimeError(
                "ArtifactSink.result() called before its owning open_put() "
                "block committed -- call it only after that `with` block "
                "has exited without raising"
            )
        return self._result

    def _spill(self) -> None:
        self._staging_object_name = _STAGING_PREFIX + str(uuid.uuid4())
        blob = self._client.bucket(self._staging_bucket_name).blob(self._staging_object_name)
        # Set before `open()`: the copy transfers staging metadata to the final object.
        blob.cache_control = _CACHE_CONTROL
        self._staging_writer = blob.open(
            "wb",
            chunk_size=SPILL_THRESHOLD_BYTES,
            ignore_flush=True,
            content_type="application/octet-stream",
            if_generation_match=0,
        )
        buffered = bytes(self._buffer)
        self._buffer.clear()
        if buffered:
            self._staging_writer.write(buffered)

    def _abort(self) -> None:
        if self._staging_writer is not None:
            # Cleanup failures leave the caller's exception as the raised one.
            with contextlib.suppress(Exception):
                self._staging_writer.__exit__(*sys.exc_info())
        self.close()

    def _commit(self) -> StoredArtifact:
        try:
            digest = "sha256:" + self._hasher.hexdigest()
            result = (
                self._commit_staged(digest)
                if self._staging_writer is not None
                else self._commit_buffered(digest)
            )
            self._result = result
            return result
        finally:
            self.close()

    def _commit_buffered(self, digest: str) -> StoredArtifact:
        data = bytes(self._buffer)
        target_bucket = self._client.bucket(self._target_bucket_name)

        def upload(object_name: str) -> None:
            blob = target_bucket.blob(object_name)
            blob.cache_control = _CACHE_CONTROL
            blob.upload_from_string(
                data, content_type="application/octet-stream", if_generation_match=0
            )

        return self._landing().land(digest, upload)

    def _commit_staged(self, digest: str) -> StoredArtifact:
        assert self._staging_writer is not None
        assert self._staging_object_name is not None
        close_failed = False
        try:
            self._staging_writer.close()
        except Exception:
            close_failed = True
        if close_failed:
            raise ArtifactWriteError(object_name=digest, digest=digest)

        staging_bucket = self._client.bucket(self._staging_bucket_name)
        staging_blob = staging_bucket.blob(self._staging_object_name)
        target_bucket = self._client.bucket(self._target_bucket_name)

        def copy(object_name: str) -> None:
            staging_bucket.copy_blob(
                staging_blob, target_bucket, new_name=object_name, if_generation_match=0
            )

        return self._landing().land(digest, copy)

    def _landing(self) -> _Landing:
        return _Landing(
            client=self._client,
            bucket_name=self._target_bucket_name,
            tier=self._tier,
            inventory=self._inventory,
            batch=self._batch,
            now=self._now,
            size_bytes=self._bytes_written,
        )


@dataclass(frozen=True)
class _Landing:
    """One rule for landing bytes, for uploads and server-side renewals."""

    client: storage.Client
    bucket_name: str
    tier: Tier
    inventory: ArtifactInventory
    batch: InventoryBatch | None
    now: Clock
    size_bytes: int

    def land(self, digest: str, write: Callable[[str], None]) -> StoredArtifact:
        """Write under the digest, else the location's name, and record the landing.

        Bytes past working-tier retention upload again under a renewal name, and the location moves
        only after that upload returns. With no location row, age counts from the object's creation,
        as the lifecycle rule does. A deduplication against expired bytes is never recorded, so it
        never becomes servable.
        """
        if self._write(write, digest, digest=digest):
            return self._record(digest, digest, uploaded=True)
        location = self.inventory.get_location(digest, tier=self.tier)
        object_name = digest if location is None else location.object_name
        if object_name != digest and self._write(write, object_name, digest=digest):
            return self._record(digest, object_name, uploaded=True)
        if location is None and self.tier != Tier.working:
            return self._record(digest, object_name, uploaded=False)
        if location is None:
            stored_at, renewed = self._created_at(object_name, digest=digest), 0
        else:
            stored_at, renewed = location.stored_at, location.renewal
        if not self._past_retention(stored_at):
            return self._record(digest, object_name, uploaded=False, stored_at=stored_at)
        for renewal in range(renewed + 1, renewed + 1 + _RENEWAL_ATTEMPTS):
            object_name = f"{digest}#r{renewal}"
            if self._write(write, object_name, digest=digest):
                return self._renew(digest, object_name, renewal=renewal, stored_at=None)
            stored_at = self._created_at(object_name, digest=digest)
            if not self._past_retention(stored_at):
                return self._renew(digest, object_name, renewal=renewal, stored_at=stored_at)
        raise ArtifactWriteError(object_name=object_name, digest=digest)

    def _created_at(self, object_name: str, *, digest: str) -> datetime:
        """Raises `ArtifactWriteError` when the object has gone or the read fails."""
        created: datetime | None = None
        try:
            blob = self.client.bucket(self.bucket_name).get_blob(object_name)
            created = None if blob is None else blob.time_created
        except Exception:
            created = None
        if created is None:
            raise ArtifactWriteError(object_name=object_name, digest=digest)
        return created

    def _past_retention(self, stored_at: datetime) -> bool:
        return self.tier == Tier.working and working_tier_expired(stored_at, now=self.now())

    @staticmethod
    def _write(write: Callable[[str], None], object_name: str, *, digest: str) -> bool:
        """False when the name already has an object."""
        landed = False
        write_failed = False
        try:
            write(object_name)
            landed = True
        except PreconditionFailed:
            pass
        except ArtifactStoreError:
            raise
        except Exception:
            write_failed = True
        if write_failed:
            raise ArtifactWriteError(object_name=object_name, digest=digest)
        return landed

    def _record(
        self,
        digest: str,
        object_name: str,
        *,
        uploaded: bool,
        stored_at: datetime | None = None,
    ) -> StoredArtifact:
        self._owe(
            InventoryEntry(
                digest=digest,
                tier=self.tier,
                bucket=self.bucket_name,
                object_name=object_name,
                size_bytes=self.size_bytes,
                uploaded=uploaded,
                stored_at=stored_at,
            )
        )
        return self._stored(object_name, digest=digest, deduplicated=not uploaded)

    def _renew(
        self, digest: str, object_name: str, *, renewal: int, stored_at: datetime | None
    ) -> StoredArtifact:
        self._owe(
            InventoryEntry(
                digest=digest,
                tier=self.tier,
                bucket=self.bucket_name,
                object_name=object_name,
                size_bytes=self.size_bytes,
                uploaded=stored_at is None,
                stored_at=stored_at,
                renewal=renewal,
            )
        )
        return self._stored(object_name, digest=digest, deduplicated=stored_at is not None)

    def _owe(self, entry: InventoryEntry) -> None:
        if self.batch is not None:
            self.batch.add(entry)
        elif entry.renewal is not None:
            self.inventory.renew(
                digest=entry.digest,
                tier=entry.tier,
                bucket=entry.bucket,
                object_name=entry.object_name,
                size_bytes=entry.size_bytes,
                renewal=entry.renewal,
                stored_at=entry.stored_at,
            )
        else:
            self.inventory.record(
                digest=entry.digest,
                tier=entry.tier,
                bucket=entry.bucket,
                object_name=entry.object_name,
                size_bytes=entry.size_bytes,
                uploaded=entry.uploaded,
                stored_at=entry.stored_at,
            )

    def _stored(self, object_name: str, *, digest: str, deduplicated: bool) -> StoredArtifact:
        return StoredArtifact(
            digest=digest,
            tier=self.tier,
            bucket=self.bucket_name,
            object_name=object_name,
            size_bytes=self.size_bytes,
            deduplicated=deduplicated,
        )


def file_location(
    version: v2_versions.Version, format_: v2_versions.FileFormat
) -> tuple[Tier, str]:
    """Kept versions read from the pinned bucket. Raises `KeyError` for a format the version lacks."""
    tier = Tier.pinned if version.kept_at is not None else Tier.working
    return tier, version.files[format_].object_name


class LiveArtifactStore:
    """GCS-backed `ArtifactStore`.

    Signed URLs are cached by tier, object, TTL and headers, so subjects sharing bytes cannot share
    the wrong headers.
    """

    def __init__(
        self,
        *,
        buckets: Mapping[Tier, str],
        inventory: ArtifactInventory,
        client: storage.Client | None = None,
        clock: Callable[[], float] = time.monotonic,
        now: Clock = utc_now,
        copy_bounds: CopyBounds = DEFAULT_COPY_BOUNDS,
    ) -> None:
        missing_tiers = [tier for tier in Tier if tier not in buckets]
        if missing_tiers:
            raise ValueError(
                f"buckets is missing an entry for tier(s): "
                f"{[tier.value for tier in missing_tiers]!r}"
            )
        # Refuses an emulator outside the local stack at start-up.
        emulator_host()
        self._buckets = dict(buckets)
        self._inventory = inventory
        self._client = client if client is not None else storage.Client()
        self._clock = clock
        self._now = now
        self._copy_bounds = copy_bounds
        self._copy_retry = DEFAULT_RETRY.with_timeout(copy_bounds.retry_deadline)
        self._copy_timeout = (copy_bounds.connect, copy_bounds.read)
        self._url_cache: dict[_UrlCacheKey, _CachedUrl] = {}
        self._url_cache_lock = threading.Lock()
        self._batch: InventoryBatch | None = None

    def deferred(self, batch: InventoryBatch) -> LiveArtifactStore:
        view = copy.copy(self)
        view._batch = batch
        return view

    def named_objects(self, tier: Tier) -> GcsNamedObjects:
        return GcsNamedObjects(client=self._client, bucket=self._buckets[tier], tier=tier.value)

    def named_copies(self, *, source: Tier, target: Tier) -> GcsNamedCopies:
        return GcsNamedCopies(
            client=self._client,
            source=self._buckets[source],
            target=self._buckets[target],
            target_tier=target.value,
        )

    def renewing(self, *, within: timedelta) -> LiveArtifactStore:
        view = copy.copy(self)
        now = self._now
        view._now = lambda: now() + within
        return view

    def renew(
        self, digest: str, *, size_bytes: int, within: timedelta = timedelta(0)
    ) -> StoredArtifact:
        """Renew by rewriting the object server-side, so no bytes enter this process.

        The copy lands under staging first and is copied on only when its checksums match, so a
        renewal name never has unchecked bytes. The source is not rehashed: each name is written
        once, after hashing or a checked copy.
        """
        if within:
            return self.renewing(within=within).renew(digest, size_bytes=size_bytes)
        tier = Tier.working
        location = self._inventory.get_location(digest, tier=tier)
        if location is None:
            raise ArtifactNotFoundError(digest=digest, tier=tier)
        self._check_bucket(
            location.bucket, object_name=location.object_name, digest=digest, tier=tier
        )
        bucket = self._client.bucket(location.bucket)
        source: storage.Blob | None = None
        read_failed = False
        try:
            source = bucket.get_blob(
                location.object_name, timeout=self._copy_timeout, retry=self._copy_retry
            )
        except Exception:
            read_failed = True
        if read_failed:
            raise ArtifactWriteError(object_name=location.object_name, digest=digest)
        if source is None:
            raise ArtifactNotFoundError(digest=digest, tier=tier)
        if source.size != size_bytes:
            raise ArtifactCopyMismatchError(
                digest=digest, tier=tier, object_name=location.object_name
            )

        staged: list[storage.Blob] = []

        def rewrite(object_name: str) -> None:
            if not staged:
                name = _STAGING_PREFIX + str(uuid.uuid4())
                staging = bucket.blob(name)
                self._rewrite(source, staging, digest=digest, object_name=name)
                staged.append(staging)
            self._rewrite(
                staged[0], bucket.blob(object_name), digest=digest, object_name=object_name
            )

        landing = _Landing(
            client=self._client,
            bucket_name=location.bucket,
            tier=tier,
            inventory=self._inventory,
            batch=self._batch,
            now=self._now,
            size_bytes=size_bytes,
        )
        return landing.land(digest, rewrite)

    def _rewrite(
        self, source: storage.Blob, target: storage.Blob, *, digest: str, object_name: str
    ) -> None:
        """Raises `PreconditionFailed`, `ArtifactNotFoundError` or `ArtifactCopyMismatchError`."""
        target.content_type = source.content_type
        target.cache_control = source.cache_control
        if source.metadata:
            target.metadata = source.metadata
        token: str | None = None
        gone = False
        try:
            while True:
                token, _rewritten, _total = target.rewrite(
                    source,
                    token=token,
                    if_generation_match=0,
                    timeout=self._copy_timeout,
                    retry=self._copy_retry,
                )
                if token is None:
                    break
        except NotFound:
            gone = True
        if gone:
            raise ArtifactNotFoundError(digest=digest, tier=Tier.working)
        if not _same_checksums(source, target):
            raise ArtifactCopyMismatchError(
                digest=digest, tier=Tier.working, object_name=object_name
            )

    def put(self, data: bytes, *, tier: Tier) -> StoredArtifact:
        with self.open_put(tier=tier) as sink:
            sink.write(data)
        return sink.result()

    @contextmanager
    def open_put(self, *, tier: Tier) -> Generator[ArtifactSink, None, None]:
        sink = _HashingSink(
            client=self._client,
            staging_bucket_name=self._buckets[Tier.working],
            target_bucket_name=self._buckets[tier],
            tier=tier,
            inventory=self._inventory,
            batch=self._batch,
            now=self._now,
        )
        try:
            yield sink
        except BaseException:
            sink._abort()
            raise
        else:
            sink._commit()

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes:
        location = self._inventory.get_location(artifact_digest, tier=tier)
        if location is None:
            raise ArtifactNotFoundError(digest=artifact_digest, tier=tier)
        self._check_bucket(
            location.bucket, object_name=location.object_name, digest=artifact_digest, tier=tier
        )
        blob = self._client.bucket(location.bucket).blob(location.object_name)
        try:
            data = blob.download_as_bytes()
        except NotFound:
            data = None
        if data is None:
            raise ArtifactNotFoundError(digest=artifact_digest, tier=tier)
        computed_digest = _digest_of(data)
        if computed_digest != artifact_digest:
            raise ArtifactIntegrityError(
                digest=artifact_digest, tier=tier, computed_digest=computed_digest
            )
        return data

    def location(self, digest: str, *, tier: Tier) -> ArtifactLocation | None:
        return self._inventory.get_location(digest, tier=tier)

    def signed_location_url(
        self,
        digest: str,
        *,
        tier: Tier,
        bucket: str,
        object_name: str,
        ttl: timedelta,
        response_type: str,
        response_disposition: str,
        method: SignedMethod = "GET",
    ) -> str:
        cache_key = (
            tier,
            digest,
            bucket,
            object_name,
            ttl.total_seconds(),
            response_type,
            response_disposition,
            method,
        )
        cached = self._cached_url(cache_key)
        if cached is not None:
            return cached.url
        # Start cache age before signing, since expiry starts at sign time.
        signed_at = self._clock()
        self._check_bucket(bucket, object_name=object_name, digest=digest, tier=tier)
        count("sign_blob_calls")
        url = sign_get_url(
            client=self._client,
            bucket=bucket,
            object_name=object_name,
            digest=digest,
            ttl=ttl,
            response_type=response_type,
            response_disposition=response_disposition,
            method=method,
        )
        with self._url_cache_lock:
            self._url_cache[cache_key] = _CachedUrl(signed_at=signed_at, url=url)
            stale_before = signed_at - SIGNED_URL_REUSE_WINDOW.total_seconds()
            for key, entry in list(self._url_cache.items()):
                if entry.signed_at <= stale_before:
                    del self._url_cache[key]
        return url

    def _cached_url(self, cache_key: _UrlCacheKey) -> _CachedUrl | None:
        with self._url_cache_lock:
            cached = self._url_cache.get(cache_key)
        if cached is None:
            return None
        if self._clock() - cached.signed_at >= SIGNED_URL_REUSE_WINDOW.total_seconds():
            return None
        return cached

    def _check_bucket(self, bucket: str, *, object_name: str, digest: str, tier: Tier) -> None:
        if bucket != self._buckets[tier]:
            raise ArtifactLocationDriftError(
                digest=digest, tier=tier, stored_bucket=bucket, stored_object_name=object_name
            )

    def exists(self, digest: str, *, tier: Tier) -> bool:
        bucket = self._client.bucket(self._buckets[tier])
        blob = bucket.get_blob(
            digest,
            timeout=_EXISTS_ATTEMPT_SECONDS,
            retry=DEFAULT_RETRY.with_timeout(_EXISTS_DEADLINE_SECONDS),
        )
        return blob is not None

    def copy(
        self,
        digest: str,
        *,
        from_tier: Tier,
        to_tier: Tier,
        source: tuple[str, str] | None = None,
    ) -> StoredArtifact:
        """GCS also answers 404 for a missing destination bucket, so `ArtifactNotFoundError` is
        raised only when the source object is absent.
        """
        if source is None:
            location = self._inventory.get_location(digest, tier=from_tier)
            if location is None:
                raise ArtifactNotFoundError(digest=digest, tier=from_tier)
            source = (location.bucket, location.object_name)
        source_bucket_name, source_object_name = source
        source_bucket = self._client.bucket(source_bucket_name)
        source_blob = source_bucket.blob(source_object_name)
        dest_bucket_name = self._buckets[to_tier]
        dest_bucket = self._client.bucket(dest_bucket_name)

        deduplicated = False
        source_missing = False
        copy_failed = False
        size_bytes: int | None = None
        try:
            dest_blob = source_bucket.copy_blob(
                source_blob,
                dest_bucket,
                new_name=digest,
                if_generation_match=0,
                timeout=self._copy_timeout,
                retry=self._copy_retry,
            )
            size_bytes = dest_blob.size
        except PreconditionFailed:
            deduplicated = True
        except NotFound:
            try:
                source_missing = (
                    source_bucket.get_blob(
                        source_object_name,
                        timeout=self._copy_timeout,
                        retry=self._copy_retry,
                    )
                    is None
                )
            except Exception:
                source_missing = False
            copy_failed = not source_missing
        except Exception:
            copy_failed = True
        if source_missing:
            raise ArtifactNotFoundError(digest=digest, tier=from_tier)
        if copy_failed:
            raise ArtifactWriteError(object_name=digest, digest=digest)
        if size_bytes is None:
            existing = dest_bucket.get_blob(
                digest, timeout=self._copy_timeout, retry=self._copy_retry
            )
            if existing is None:
                raise ArtifactWriteError(object_name=digest, digest=digest)
            size_bytes = existing.size

        entry = InventoryEntry(
            digest=digest,
            tier=to_tier,
            bucket=dest_bucket_name,
            object_name=digest,
            size_bytes=size_bytes,
            uploaded=not deduplicated,
        )
        if self._batch is not None:
            self._batch.add(entry)
        else:
            self._inventory.record(
                digest=digest,
                tier=to_tier,
                bucket=dest_bucket_name,
                object_name=digest,
                size_bytes=size_bytes,
                uploaded=not deduplicated,
            )
        return StoredArtifact(
            digest=digest,
            tier=to_tier,
            bucket=dest_bucket_name,
            object_name=digest,
            size_bytes=size_bytes,
            deduplicated=deduplicated,
        )

    def list(self, *, tier: Tier) -> frozenset[str]:
        return frozenset(
            blob.name
            for blob in self._client.list_blobs(self._buckets[tier], match_glob="sha256:*")
        )


@dataclass(frozen=True)
class _CachedUrl:
    signed_at: float
    url: str


# Tier, digest, bucket, object name, TTL seconds, response type, disposition, method.
type _UrlCacheKey = tuple[Tier, str, str, str, float, str, str, SignedMethod]


def _same_checksums(source: storage.Blob, copy: storage.Blob) -> bool:
    """A composite object has no MD5, so CRC32C alone decides for it."""
    if source.crc32c is None or copy.crc32c != source.crc32c:
        return False
    return source.md5_hash is None or copy.md5_hash is None or copy.md5_hash == source.md5_hash


def _digest_of(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()
