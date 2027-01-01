"""Reads and writes artefact bytes for `gs://` and `file://` URIs.

Missing paths raise `FileNotFoundError`, and failed conditional writes return `False`. `gs://` needs
`dfo-data-tools[coverage]`.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import os
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from google.cloud import storage


class ArtifactUriError(ValueError):
    """An unsupported URI scheme, or a GCS URI with no bucket."""


_POOL_CONNECTIONS: Final = 16
"""Covers the parallel reads of a server start."""

_client_lock = threading.Lock()


def _client() -> storage.Client:
    """One client per process, built under a lock; a failed build is not kept."""
    with _client_lock:
        return _build_client()


@functools.cache
def _build_client() -> storage.Client:
    from google.cloud import storage
    from requests.adapters import HTTPAdapter

    client = storage.Client()
    # The library has no public pool size setting, and its default closes connections beyond 10.
    client._http.mount("https://", HTTPAdapter(pool_maxsize=_POOL_CONNECTIONS))
    return client


def join_uri(base_uri: str, *parts: str) -> str:
    joined = base_uri.rstrip("/")
    for part in parts:
        joined = f"{joined}/{part.strip('/')}"
    return joined


def read_uri_bytes(uri: str) -> bytes:
    """Raises `ArtifactUriError` or `FileNotFoundError`."""
    parsed = urlsplit(uri)
    if parsed.scheme == "file":
        return Path(parsed.path).read_bytes()
    if parsed.scheme == "gs":
        return _read_gs(bucket=parsed.netloc, object_name=parsed.path.lstrip("/"))
    raise ArtifactUriError(
        f"unsupported scheme {parsed.scheme!r} in URI {uri!r}; expected gs:// or file://"
    )


def _read_gs(*, bucket: str, object_name: str) -> bytes:
    if not bucket:
        raise ArtifactUriError(f"gs:// URI names no bucket (object {object_name!r})")
    from google.api_core.exceptions import NotFound

    blob = _client().bucket(bucket).blob(object_name)
    try:
        return blob.download_as_bytes(single_shot_download=True)
    except NotFound as exc:
        raise FileNotFoundError(f"gs://{bucket}/{object_name} does not exist") from exc


def write_uri_bytes(uri: str, data: bytes) -> None:
    parsed = urlsplit(uri)
    if parsed.scheme == "file":
        path = Path(parsed.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return
    if parsed.scheme == "gs":
        _write_gs(bucket=parsed.netloc, object_name=parsed.path.lstrip("/"), data=data)
        return
    raise ArtifactUriError(
        f"unsupported scheme {parsed.scheme!r} in URI {uri!r}; expected gs:// or file://"
    )


def _write_gs(*, bucket: str, object_name: str, data: bytes) -> None:
    if not bucket:
        raise ArtifactUriError(f"gs:// URI names no bucket (object {object_name!r})")

    blob = _client().bucket(bucket).blob(object_name)
    blob.upload_from_string(data)


def download_uri_to_path(uri: str, path: Path) -> None:
    """A `gs://` object is held in memory until written."""
    parsed = urlsplit(uri)
    if parsed.scheme == "file":
        shutil.copyfile(parsed.path, path)
        return
    if parsed.scheme == "gs":
        _download_gs(bucket=parsed.netloc, object_name=parsed.path.lstrip("/"), path=path)
        return
    raise ArtifactUriError(
        f"unsupported scheme {parsed.scheme!r} in URI {uri!r}; expected gs:// or file://"
    )


def _download_gs(*, bucket: str, object_name: str, path: Path) -> None:
    if not bucket:
        raise ArtifactUriError(f"gs:// URI names no bucket (object {object_name!r})")
    from google.api_core.exceptions import NotFound

    blob = _client().bucket(bucket).blob(object_name)
    try:
        blob.download_to_filename(str(path), single_shot_download=True)
    except NotFound as exc:
        raise FileNotFoundError(f"gs://{bucket}/{object_name} does not exist") from exc


def read_uri_bytes_and_generation(uri: str) -> tuple[bytes, str] | None:
    """Bytes and version token from one read, `None` if absent. Local files use SHA-256."""
    parsed = urlsplit(uri)
    if parsed.scheme == "file":
        path = Path(parsed.path)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None
        return data, hashlib.sha256(data).hexdigest()
    if parsed.scheme == "gs":
        return _read_gs_with_generation(bucket=parsed.netloc, object_name=parsed.path.lstrip("/"))
    raise ArtifactUriError(
        f"unsupported scheme {parsed.scheme!r} in URI {uri!r}; expected gs:// or file://"
    )


def read_uri_bytes_and_epoch(uri: str) -> tuple[bytes, int] | None:
    """Bytes and storage epoch, which rises on every write. Local files use mtime in nanoseconds."""
    parsed = urlsplit(uri)
    if parsed.scheme == "file":
        path = Path(parsed.path)
        try:
            with path.open("rb") as handle:
                epoch = os.fstat(handle.fileno()).st_mtime_ns
                return handle.read(), epoch
        except FileNotFoundError:
            return None
    if parsed.scheme == "gs":
        read = _read_gs_with_generation(bucket=parsed.netloc, object_name=parsed.path.lstrip("/"))
        return None if read is None else (read[0], int(read[1]))
    raise ArtifactUriError(
        f"unsupported scheme {parsed.scheme!r} in URI {uri!r}; expected gs:// or file://"
    )


def _read_file_generation(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_gs_with_generation(*, bucket: str, object_name: str) -> tuple[bytes, str] | None:
    if not bucket:
        raise ArtifactUriError(f"gs:// URI names no bucket (object {object_name!r})")
    from google.api_core.exceptions import NotFound

    blob = _client().bucket(bucket).blob(object_name)
    try:
        data = blob.download_as_bytes(single_shot_download=True)
    except NotFound:
        return None
    if blob.generation is None:
        raise RuntimeError(f"gs://{bucket}/{object_name} downloaded with no generation header")
    return data, str(blob.generation)


def write_uri_bytes_if_unchanged(uri: str, data: bytes, *, expected_generation: str | None) -> bool:
    """Write only when the token matches `expected_generation`; `None` requires absence.

    Identical bytes after a GCS precondition failure mean the write committed and its response was
    lost.
    """
    parsed = urlsplit(uri)
    if parsed.scheme == "file":
        return _write_file_if_unchanged(
            Path(parsed.path), data, expected_generation=expected_generation
        )
    if parsed.scheme == "gs":
        return _write_gs_if_unchanged(
            bucket=parsed.netloc,
            object_name=parsed.path.lstrip("/"),
            data=data,
            expected_generation=expected_generation,
        )
    raise ArtifactUriError(
        f"unsupported scheme {parsed.scheme!r} in URI {uri!r}; expected gs:// or file://"
    )


def _write_file_if_unchanged(path: Path, data: bytes, *, expected_generation: str | None) -> bool:
    # One attempt, so no retry can obscure whether this write landed.
    if _read_file_generation(path) != expected_generation:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def _write_gs_if_unchanged(
    *, bucket: str, object_name: str, data: bytes, expected_generation: str | None
) -> bool:
    if not bucket:
        raise ArtifactUriError(f"gs:// URI names no bucket (object {object_name!r})")
    from google.api_core.exceptions import PreconditionFailed

    blob = _client().bucket(bucket).blob(object_name)
    match = int(expected_generation) if expected_generation is not None else 0
    try:
        blob.upload_from_string(data, if_generation_match=match)
    except PreconditionFailed:
        # GCS retries uploads, so a committed write whose response was lost fails its retry.
        # Matching bytes confirm it.
        try:
            current = _read_gs(bucket=bucket, object_name=object_name)
        except FileNotFoundError:
            return False
        return current == data
    return True


def list_uri_object_times(uri: str) -> dict[str, float]:
    """A missing prefix gives an empty mapping."""
    parsed = urlsplit(uri)
    if parsed.scheme == "file":
        return _list_file_object_times(Path(parsed.path))
    if parsed.scheme == "gs":
        return _list_gs_object_times(bucket=parsed.netloc, prefix=parsed.path.lstrip("/"))
    raise ArtifactUriError(
        f"unsupported scheme {parsed.scheme!r} in URI {uri!r}; expected gs:// or file://"
    )


def _list_file_object_times(path: Path) -> dict[str, float]:
    if not path.is_dir():
        return {}
    return {
        found.relative_to(path).as_posix(): found.stat().st_mtime
        for found in path.rglob("*")
        if found.is_file()
    }


def _list_gs_object_times(*, bucket: str, prefix: str) -> dict[str, float]:
    if not bucket:
        raise ArtifactUriError(f"gs:// URI names no bucket (prefix {prefix!r})")

    prefix = prefix.rstrip("/") + "/"
    return {
        blob.name[len(prefix) :]: blob.time_created.timestamp()
        for blob in _client().list_blobs(bucket, prefix=prefix)
        if blob.time_created is not None
    }


def list_uri_object_generations(uri: str) -> dict[str, tuple[float, str]]:
    """The token is what `delete_uri_if_unchanged` takes. A missing prefix gives an empty mapping."""
    parsed = urlsplit(uri)
    if parsed.scheme == "file":
        return _list_file_object_generations(Path(parsed.path))
    if parsed.scheme == "gs":
        return _list_gs_object_generations(bucket=parsed.netloc, prefix=parsed.path.lstrip("/"))
    raise ArtifactUriError(
        f"unsupported scheme {parsed.scheme!r} in URI {uri!r}; expected gs:// or file://"
    )


def _list_file_object_generations(path: Path) -> dict[str, tuple[float, str]]:
    if not path.is_dir():
        return {}
    listed = {}
    for found in path.rglob("*"):
        if found.is_file():
            with found.open("rb") as handle:
                token = hashlib.file_digest(handle, "sha256").hexdigest()
            listed[found.relative_to(path).as_posix()] = (found.stat().st_mtime, token)
    return listed


def _list_gs_object_generations(*, bucket: str, prefix: str) -> dict[str, tuple[float, str]]:
    if not bucket:
        raise ArtifactUriError(f"gs:// URI names no bucket (prefix {prefix!r})")

    prefix = prefix.rstrip("/") + "/"
    return {
        blob.name[len(prefix) :]: (blob.time_created.timestamp(), str(blob.generation))
        for blob in _client().list_blobs(bucket, prefix=prefix)
        if blob.time_created is not None and blob.generation is not None
    }


def delete_uri_if_unchanged(uri: str, *, expected_generation: str) -> bool:
    """`False` for an absent or replaced object."""
    parsed = urlsplit(uri)
    if parsed.scheme == "file":
        path = Path(parsed.path)
        if _read_file_generation(path) != expected_generation:
            return False
        path.unlink(missing_ok=True)
        return True
    if parsed.scheme == "gs":
        return _delete_gs_if_unchanged(
            bucket=parsed.netloc,
            object_name=parsed.path.lstrip("/"),
            expected_generation=expected_generation,
        )
    raise ArtifactUriError(
        f"unsupported scheme {parsed.scheme!r} in URI {uri!r}; expected gs:// or file://"
    )


def _delete_gs_if_unchanged(*, bucket: str, object_name: str, expected_generation: str) -> bool:
    if not bucket:
        raise ArtifactUriError(f"gs:// URI names no bucket (object {object_name!r})")
    from google.api_core.exceptions import NotFound, PreconditionFailed

    blob = _client().bucket(bucket).blob(object_name)
    try:
        blob.delete(if_generation_match=int(expected_generation))
    except (NotFound, PreconditionFailed):
        return False
    return True


def delete_uri_prefix(uri: str) -> None:
    """A missing prefix is a no-op."""
    parsed = urlsplit(uri)
    if parsed.scheme == "file":
        path = Path(parsed.path)
        if path.exists():
            shutil.rmtree(path)
        return
    if parsed.scheme == "gs":
        _delete_gs_prefix(bucket=parsed.netloc, prefix=parsed.path.lstrip("/"))
        return
    raise ArtifactUriError(
        f"unsupported scheme {parsed.scheme!r} in URI {uri!r}; expected gs:// or file://"
    )


def _delete_gs_prefix(*, bucket: str, prefix: str) -> None:
    if not bucket:
        raise ArtifactUriError(f"gs:// URI names no bucket (prefix {prefix!r})")
    from google.api_core.exceptions import NotFound

    prefix = prefix.rstrip("/") + "/"
    for blob in _client().list_blobs(bucket, prefix=prefix):
        # A concurrent prune of the same build may have deleted it, which is not an error.
        with contextlib.suppress(NotFound):
            blob.delete()


__all__ = [
    "ArtifactUriError",
    "delete_uri_if_unchanged",
    "delete_uri_prefix",
    "download_uri_to_path",
    "join_uri",
    "list_uri_object_generations",
    "list_uri_object_times",
    "read_uri_bytes",
    "read_uri_bytes_and_epoch",
    "read_uri_bytes_and_generation",
    "write_uri_bytes",
    "write_uri_bytes_if_unchanged",
]
