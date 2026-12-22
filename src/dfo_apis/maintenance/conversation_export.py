"""The conversation export `ai` writes for the cited-frame backfill and its gate.

`ai`'s harness job `harness.cited_frames_export` reads the frame pairs its stored conversations
cite and writes them to `ai`'s frame bucket under `exports/conversation-frames/v1/`, as JSON
Lines: a header `{"export_version": 1, "generated_at", "conversations", "pairs"}`, then one line
per distinct pair `{"spec_id", "content_version", "roles", "conversations", "last_seen"}`. It
prints the object's name and the SHA-256 of its bytes, which the operator hands to
`admin backfill-cited-frames` and `admin cited-frames-gate`.

`read_pinned_object` reads one object an operator names with the SHA-256 of its bytes, and
refuses it (`ExportRefused`, with a `Refusal` reason) when it is absent or the read fails, a
denied permission or missing credentials among them (`unreadable`, naming the cause), or its
bytes hash to another SHA-256 (`digest_mismatch`). Every maintenance input read from a bucket
goes through it: the conversation export, and the rehearsal report and snapshot `admin
load-id-map` and `admin prove-ops` read (`bucket_reads` opens the bucket).

`read_conversation_export` reads the export through `read_pinned_object` and also refuses it
when when the header's `pairs` differs from
the number of pair lines, when its `generated_at` is more than `EXPORT_MAX_AGE` before now, or
when a line does not parse as the format states. Each pair's `roles` lists how conversations
name it (`Role`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from google.cloud import storage

from dfo_apis.stores.artifacts.named import GcsNamedObjects, NamedReads, ObjectMissing
from dfo_data_tools.platform.telemetry.job_output import failure_text

EXPORT_VERSION = 1
EXPORT_MAX_AGE = timedelta(hours=24)
"""The oldest export a run accepts, from its header's `generated_at`."""


class Role(StrEnum):
    """How a conversation names a pair."""

    SERVED = "served"
    """A card's frame, the pair the platform served it."""
    REQUESTED = "requested"
    """The pair a card's write named, when the platform served another."""
    MEMBER = "member"
    """A retrieval a card's or a fetched frame's lineage rests on."""
    FETCHED = "fetched"
    """A frame a turn fetched or built."""


class Refusal(StrEnum):
    """Why an export was refused."""

    UNREADABLE = "unreadable"
    DIGEST_MISMATCH = "digest_mismatch"
    PAIR_COUNT_MISMATCH = "pair_count_mismatch"
    STALE = "stale"
    MALFORMED = "malformed"


class ExportRefused(Exception):
    """The conversation export cannot be used, with its `reason`."""

    message_quotes_no_row = True

    def __init__(self, reason: Refusal, detail: str) -> None:
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class ExportedPair:
    """One pair the conversations cite and how they name it."""

    spec_id: str
    content_version: str
    roles: frozenset[Role]

    @property
    def pair(self) -> tuple[str, str]:
        return self.spec_id, self.content_version


@dataclass(frozen=True)
class ConversationExport:
    """A verified export: its object, when it was generated, and its pairs in file order."""

    object_name: str
    generated_at: datetime
    pairs: tuple[ExportedPair, ...]


@contextmanager
def bucket_reads(bucket: str) -> Generator[NamedReads]:
    """Reads of the objects of `bucket`, through a storage client closed on exit.

    Raises:
        ExportRefused: No storage client could be made, as with no credentials (`UNREADABLE`).
    """
    try:
        client = storage.Client()
    except Exception as exc:
        raise ExportRefused(
            Refusal.UNREADABLE,
            f"no storage client for gs://{bucket}: {failure_text(exc)}",
        ) from exc
    try:
        yield GcsNamedObjects(client=client, bucket=bucket)
    finally:
        client.close()


def read_pinned_object(reads: NamedReads, object_name: str, *, sha256: str) -> bytes:
    """The bytes of the object `object_name` in `reads`, verified against `sha256`.

    Raises:
        ExportRefused: The object is absent or its read failed, as on a denied permission
            (`UNREADABLE`), or its bytes hash to another SHA-256 (`DIGEST_MISMATCH`).
    """
    try:
        data = reads.read(object_name)
    except ObjectMissing:
        raise ExportRefused(
            Refusal.UNREADABLE, f"gs://{reads.bucket}/{object_name} does not exist"
        ) from None
    except Exception as exc:
        # The storage boundary: a denied grant, missing credentials or a transport failure.
        raise ExportRefused(
            Refusal.UNREADABLE,
            f"gs://{reads.bucket}/{object_name} could not be read: {failure_text(exc)}",
        ) from exc
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256.lower():
        raise ExportRefused(
            Refusal.DIGEST_MISMATCH,
            f"gs://{reads.bucket}/{object_name} hashes to {digest}, not {sha256}",
        )
    return data


def read_conversation_export(
    reads: NamedReads, object_name: str, *, sha256: str, now: datetime
) -> ConversationExport:
    """Read the export `object_name` from `reads` and verify it against `sha256` and `now`.

    Raises:
        ExportRefused: The object is absent, its bytes hash to another SHA-256, its header's
            pair count differs from its pair lines, it was generated more than
            `EXPORT_MAX_AGE` before `now`, or a line does not parse.
    """
    data = read_pinned_object(reads, object_name, sha256=sha256)
    try:
        header, *lines = [json.loads(line) for line in data.decode().splitlines() if line]
        if header.get("export_version") != EXPORT_VERSION:
            raise ValueError(f"export_version {header.get('export_version')!r}")
        generated_at = datetime.fromisoformat(header["generated_at"])
        if generated_at.tzinfo is None:
            raise ValueError(f"generated_at {header['generated_at']!r} names no time zone")
        declared = header["pairs"]
        pairs = tuple(_pair(line) for line in lines)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ExportRefused(Refusal.MALFORMED, failure_text(exc)) from None
    if declared != len(pairs):
        raise ExportRefused(
            Refusal.PAIR_COUNT_MISMATCH,
            f"the header counts {declared} pairs and the export has {len(pairs)}",
        )
    if now - generated_at > EXPORT_MAX_AGE:
        raise ExportRefused(
            Refusal.STALE, f"generated at {generated_at.isoformat()}, over {EXPORT_MAX_AGE} ago"
        )
    return ConversationExport(object_name=object_name, generated_at=generated_at, pairs=pairs)


def _pair(line: object) -> ExportedPair:
    """The pair of one export line.

    Raises:
        ValueError: The line is not an object with two text members and known roles.
    """
    if not isinstance(line, dict):
        raise TypeError(f"a pair line is a {type(line).__name__}")
    spec_id, content_version = line["spec_id"], line["content_version"]
    if not isinstance(spec_id, str) or not isinstance(content_version, str):
        raise TypeError(f"pair ({spec_id!r}, {content_version!r}) is not two strings")
    roles = frozenset(Role(role) for role in line["roles"])
    if not roles:
        raise ValueError(f"{spec_id}@{content_version} has no role")
    return ExportedPair(spec_id=spec_id, content_version=content_version, roles=roles)


__all__ = [
    "EXPORT_MAX_AGE",
    "EXPORT_VERSION",
    "ConversationExport",
    "ExportRefused",
    "ExportedPair",
    "Refusal",
    "Role",
    "bucket_reads",
    "read_conversation_export",
    "read_pinned_object",
]
