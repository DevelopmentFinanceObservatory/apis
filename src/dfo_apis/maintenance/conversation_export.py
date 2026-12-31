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
when the header's `pairs` differs from
the number of pair lines, when its `generated_at` is more than `EXPORT_MAX_AGE` before now, or
when a line does not parse as the format states (`malformed`, naming the line and the member at
fault, and no value of the export). Each pair's `roles` lists how conversations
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
from typing import Any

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


def read_object(reads: NamedReads, object_name: str) -> bytes:
    """The bytes of the object `object_name` in `reads`.

    Raises:
        ExportRefused: The object is absent or its read failed, as on a denied permission
            (`UNREADABLE`).
    """
    try:
        return reads.read(object_name)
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


def read_pinned_object(reads: NamedReads, object_name: str, *, sha256: str) -> bytes:
    """The bytes of the object `object_name` in `reads`, verified against `sha256`.

    Raises:
        ExportRefused: The object cannot be read (`UNREADABLE`), or its bytes hash to another
            SHA-256 (`DIGEST_MISMATCH`).
    """
    data = read_object(reads, object_name)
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
        text = data.decode()
    except UnicodeDecodeError:
        raise ExportRefused(Refusal.MALFORMED, "the export is not UTF-8") from None
    lines = [(number, line) for number, line in enumerate(text.splitlines(), start=1) if line]
    if not lines:
        raise ExportRefused(Refusal.MALFORMED, "the export is empty")
    generated_at, declared = _header(*lines[0])
    pairs = tuple(_pair(number, line) for number, line in lines[1:])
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


def _malformed(number: int, fault: str) -> ExportRefused:
    return ExportRefused(Refusal.MALFORMED, f"line {number}: {fault}")


def _members(number: int, line: str, *names: str) -> dict[str, Any]:
    """The JSON object on `line`, the export's line `number`, which has each of `names`.

    Raises:
        ExportRefused: The line is no JSON object or lacks one of `names`.
    """
    try:
        members = json.loads(line)
    except json.JSONDecodeError as exc:
        raise _malformed(number, f"not JSON at column {exc.colno}") from None
    if not isinstance(members, dict):
        raise _malformed(number, f"a {type(members).__name__}, not an object")
    if missing := [repr(name) for name in names if name not in members]:
        raise _malformed(number, f"no {', '.join(missing)}")
    return members


def _header(number: int, line: str) -> tuple[datetime, int]:
    """When the export was generated and how many pairs its header counts.

    Raises:
        ExportRefused: The version is another, or a member is missing or not of its type.
    """
    header = _members(number, line, "export_version", "generated_at", "pairs")
    if header["export_version"] != EXPORT_VERSION:
        raise _malformed(number, f"'export_version' is not {EXPORT_VERSION}")
    try:
        generated_at = datetime.fromisoformat(header["generated_at"])
    except (TypeError, ValueError):
        raise _malformed(number, "'generated_at' is not a date and time") from None
    if generated_at.tzinfo is None:
        raise _malformed(number, "'generated_at' names no time zone")
    if not isinstance(header["pairs"], int):
        raise _malformed(number, "'pairs' is not a whole number")
    return generated_at, header["pairs"]


def _pair(number: int, line: str) -> ExportedPair:
    """The pair of one export line.

    Raises:
        ExportRefused: A member is missing, the pair is not two strings, or its roles are not
            known ones.
    """
    pair = _members(number, line, "spec_id", "content_version", "roles")
    spec_id, content_version, named = pair["spec_id"], pair["content_version"], pair["roles"]
    if not isinstance(spec_id, str) or not isinstance(content_version, str):
        raise _malformed(number, "'spec_id' and 'content_version' are not two strings")
    if not isinstance(named, list):
        raise _malformed(number, "'roles' is not a list")
    if not named:
        raise _malformed(number, "the pair has no role")
    try:
        roles = frozenset(Role(role) for role in named)
    except ValueError:
        raise _malformed(number, f"'roles' names one that is not {', '.join(Role)}") from None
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
    "read_object",
    "read_pinned_object",
]
