"""Publishes a release, freezes or unfreezes the pointer, and prunes old
releases. This is the only code that writes under `GRAPH_RELEASE_URI`.

A publish uploads the parts the bucket lacks, writes the manifest, then moves
the pointer with a generation precondition. Parts and manifests are
create-only, and the pointer write is the commit point. Every pointer write
carries an `activation` higher than the document it replaces (`next_activation`),
and the generation precondition makes each write replace exactly the document
its writer read, so readers order releases by it. A run that stops
before it leaves the serving release untouched. A pointer with `hold` set
pins the release it names until `clear_hold`, and a publish leaves it alone.
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from dfo_data_tools.platform.publication.uri import (
    delete_uri_if_unchanged,
    join_uri,
    list_uri_object_generations,
    list_uri_object_times,
    read_uri_bytes,
    read_uri_bytes_and_epoch,
    read_uri_bytes_and_generation,
    write_uri_bytes_if_unchanged,
)
from dfo_data_tools.release.format import (
    FORMAT,
    MANIFESTS_DIR,
    PARTS_DIR,
    UPGRADES_FROM,
    Manifest,
    Pointer,
    ReleaseFormatError,
    StagedPart,
    manifest_uri,
    part_uri,
    pointer_uri,
    read_pointer,
)

logger = logging.getLogger(__name__)

KEEP_RELEASES: Final[int] = 10
"""Pruning keeps the manifests of this many most recently written releases."""

KEEP_SECONDS: Final[float] = 24 * 3600
"""Pruning keeps every manifest younger than this."""


def next_activation(root_uri: str, *, now: Callable[[], float] = time.time) -> int:
    """The activation for the next write of the pointer under `root_uri`:
    the larger of one above the replaced document's activation and the current
    Unix time in microseconds.

    The replaced document's activation is its field, else its storage epoch
    (`read_uri_bytes_and_epoch`), which is also what a document that does not parse
    gives, so a hold can overwrite a corrupt pointer. A format with no pointer yet
    takes the pointer of `UPGRADES_FROM` in its place, so a first pointer exceeds the
    one it supersedes. With no pointer of either, the clock alone decides. The counter
    term keeps the number rising when the clock steps back. The clock term keeps it above
    the storage epochs already recorded. Call it just before the conditional write: a
    pointer that moved since the writer's read fails the write."""
    clock = int(now() * 1_000_000)
    floor = _replaced_activation(root_uri, FORMAT)
    if floor is None and UPGRADES_FROM is not None:
        floor = _replaced_activation(root_uri, UPGRADES_FROM)
    return clock if floor is None else max(floor + 1, clock)


def _replaced_activation(root_uri: str, format_version: int) -> int | None:
    """The activation of the pointer of `format_version`, or `None` when it has none."""
    read = read_uri_bytes_and_epoch(pointer_uri(root_uri, format_version=format_version))
    if read is None:
        return None
    data, epoch = read
    try:
        activation = Pointer.from_json(data).activation
    except ReleaseFormatError:
        return epoch
    return epoch if activation is None else activation


class PublishStatus(StrEnum):
    PUBLISHED = "published"
    """The pointer names the release."""
    HELD = "held"
    """The pointer has `hold` set, so nothing was written."""
    POINTER_MOVED = "pointer_moved"
    """The pointer's generation is not the expected one. Parts and the
    manifest may have been written. The pointer was not."""


@dataclass(frozen=True)
class PublishOutcome:
    """What a publish did. `uploaded` lists the part file identifies this call
    wrote, so a republish of unchanged parts uploads none."""

    status: PublishStatus
    release_id: str
    uploaded: tuple[str, ...]


class PartWriteError(ReleaseFormatError):
    """A part's create-only write did not land: the object exists with other
    bytes, or vanished between the failed write and its re-read."""


def publish_release(
    root_uri: str,
    *,
    staged: Sequence[StagedPart],
    manifest: Manifest,
    expected_pointer_generation: str | None,
    wall_clock: Callable[[], float] = time.time,
) -> PublishOutcome:
    """Publishes `manifest` with the part files in `staged`.

    `expected_pointer_generation` is the pointer's token from the caller's
    read (`None` when it read no pointer). The pointer is checked before
    anything is uploaded, so a frozen or moved pointer costs one read.
    `staged` must include exactly the parts the manifest names. Raises
    `ValueError` when it does not, `ReleaseFormatError` when the pointer or
    an existing manifest under this release id does not parse, and
    `PartWriteError` when a part the listing lacked does not land, before
    the manifest or pointer is written. `wall_clock` reads Unix seconds for the
    activation.
    """
    release_id = manifest.release_id
    staged_names = {part.ref.file_name for part in staged}
    named = {ref.file_name for ref in manifest.parts}
    if staged_names != named:
        raise ValueError(
            f"staged parts differ from the manifest's: {len(staged_names - named)} staged "
            f"part(s) unnamed, {len(named - staged_names)} named part(s) unstaged"
        )

    found = read_uri_bytes_and_generation(pointer_uri(root_uri))
    if (found[1] if found is not None else None) != expected_pointer_generation:
        return PublishOutcome(PublishStatus.POINTER_MOVED, release_id, ())
    if found is not None and Pointer.from_json(found[0]).hold is not None:
        return PublishOutcome(PublishStatus.HELD, release_id, ())

    # One listing finds the parts earlier releases share, so a republish
    # uploads none of them.
    present = list_uri_object_times(join_uri(root_uri, PARTS_DIR))
    uploaded = []
    for part in sorted(staged, key=lambda part: part.ref.file_name):
        if part.ref.file_name in present:
            continue
        if not write_uri_bytes_if_unchanged(
            part_uri(root_uri, part.ref), part.path.read_bytes(), expected_generation=None
        ):
            raise PartWriteError(
                f"part {part.ref.file_name} exists with other bytes or vanished during upload"
            )
        uploaded.append(part.ref.file_name)

    # A manifest already under this id identifies the same parts, since the id
    # hashes them, so it is kept as written and the pointer moves to it.
    if not write_uri_bytes_if_unchanged(
        manifest_uri(root_uri, release_id), manifest.to_json(), expected_generation=None
    ):
        Manifest.from_json(read_uri_bytes(manifest_uri(root_uri, release_id)))

    if not write_uri_bytes_if_unchanged(
        pointer_uri(root_uri),
        Pointer(
            release_id=release_id, activation=next_activation(root_uri, now=wall_clock)
        ).to_json(),
        expected_generation=expected_pointer_generation,
    ):
        return PublishOutcome(PublishStatus.POINTER_MOVED, release_id, tuple(uploaded))
    return PublishOutcome(PublishStatus.PUBLISHED, release_id, tuple(uploaded))


class HoldError(Exception):
    """A failed pointer freeze or clear: an unknown release, no pointer, a
    pointer that moved between the read and the write, or a write deadline
    that passed before the write."""


def hold_release(
    root_uri: str,
    release_id: str,
    *,
    write_by: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    wall_clock: Callable[[], float] = time.time,
) -> Pointer:
    """Freeze the pointer at `release_id`. Returns the pointer written.

    `write_by` is the latest `clock()` reading at which the pointer write may
    start. `None` does not set any deadline. Raises `HoldError` when the release has no manifest, the pointer moved during the call, or `write_by` has passed
    (nothing is written), and `ReleaseFormatError` when the manifest does not
    parse. `wall_clock` is as for `publish_release`."""
    try:
        Manifest.from_json(read_uri_bytes(manifest_uri(root_uri, release_id)))
    except FileNotFoundError as exc:
        raise HoldError(f"no manifest for release {release_id!r}") from exc
    found = read_uri_bytes_and_generation(pointer_uri(root_uri))
    pointer = Pointer(
        release_id=release_id,
        hold=release_id,
        activation=next_activation(root_uri, now=wall_clock),
    )
    _write_pointer(
        root_uri,
        pointer,
        expected_generation=found[1] if found else None,
        write_by=write_by,
        clock=clock,
    )
    return pointer


def clear_hold(
    root_uri: str,
    *,
    write_by: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    wall_clock: Callable[[], float] = time.time,
) -> Pointer:
    """Clears `hold`, leaving the same release serving until the builder
    publishes the next one. Returns the pointer as it now stands. `write_by`
    is as for `hold_release`. Raises `HoldError` when no pointer exists, it
    moved during the call, or `write_by` has passed before a needed write."""
    found = read_uri_bytes_and_generation(pointer_uri(root_uri))
    if found is None:
        raise HoldError(f"no release pointer at {pointer_uri(root_uri)}")
    current = Pointer.from_json(found[0])
    if current.hold is None:
        return current
    pointer = Pointer(
        release_id=current.release_id, activation=next_activation(root_uri, now=wall_clock)
    )
    _write_pointer(root_uri, pointer, expected_generation=found[1], write_by=write_by, clock=clock)
    return pointer


def _write_pointer(
    root_uri: str,
    pointer: Pointer,
    *,
    expected_generation: str | None,
    write_by: float | None,
    clock: Callable[[], float],
) -> None:
    if write_by is not None and clock() > write_by:
        raise HoldError("the write deadline passed before the pointer write; nothing was written")
    if not write_uri_bytes_if_unchanged(
        pointer_uri(root_uri), pointer.to_json(), expected_generation=expected_generation
    ):
        raise HoldError("the release pointer moved during this call; nothing was written")


def prune_releases(root_uri: str, *, now: float) -> tuple[str, ...]:
    """Deletes the manifests pruning does not keep and the parts no kept
    manifest names, and returns their paths under `root_uri`, sorted.

    Each format up to `FORMAT` prunes independently, since the revisions of each
    image read their format's pointer. Kept, per format: the
    `KEEP_RELEASES` most recently written manifests of that format and the
    release its pointer (`pointer_path`) names, which is the selected release when the
    pointer has an operator override. Every manifest younger than `KEEP_SECONDS` stays, and so
    does every manifest of an older format that has no pointer and every
    manifest of a format newer than `FORMAT`, which a newer image prunes.
    Each delete is conditional on the token listed, so an object rewritten
    since stays. A missing or unreadable pointer of `FORMAT`, an unreadable
    pointer of an older format, a manifest of `FORMAT` this reader cannot
    parse, or a manifest of another format whose part names do not read,
    deletes nothing.

    Run it with the build lease acquired. A publish running beside it could
    reuse an old part this deletes before its manifest names it.
    """
    try:
        pointer = read_pointer(root_uri)
    except ReleaseFormatError:
        logger.warning("prune: the release pointer does not parse; pruning nothing", exc_info=True)
        return ()
    if pointer is None:
        return ()

    manifests = list_uri_object_generations(join_uri(root_uri, MANIFESTS_DIR))
    parts_by_manifest: dict[str, frozenset[str]] = {}
    by_format: dict[int, list[str]] = defaultdict(list)
    for name in manifests:
        try:
            data = read_uri_bytes(join_uri(root_uri, MANIFESTS_DIR, name))
            foreign = _foreign_manifest(data)
            if foreign is None:
                manifest = Manifest.from_json(data)
                version, parts = FORMAT, frozenset(ref.file_name for ref in manifest.parts)
            else:
                version, parts = foreign
        except (FileNotFoundError, ReleaseFormatError):
            logger.warning(
                "prune: manifest %r does not parse; pruning nothing", name, exc_info=True
            )
            return ()
        by_format[version].append(name)
        parts_by_manifest[name] = parts

    kept = {name for name, (written, _) in manifests.items() if now - written < KEEP_SECONDS}
    for version, names in by_format.items():
        if version > FORMAT:
            kept.update(names)
            continue
        try:
            current = (
                pointer if version == FORMAT else read_pointer(root_uri, format_version=version)
            )
        except ReleaseFormatError:
            logger.warning(
                "prune: the format %d pointer does not parse; pruning nothing",
                version,
                exc_info=True,
            )
            return ()
        if current is None:
            kept.update(names)
            continue
        newest_first = sorted(names, key=lambda name: manifests[name][0], reverse=True)
        kept.update(newest_first[:KEEP_RELEASES])
        kept.add(f"{current.release_id}.json")
    named = {part for name in kept & manifests.keys() for part in parts_by_manifest[name]}

    # Manifests go first, so no manifest left behind names a deleted part.
    deleted = _delete_unkept(root_uri, MANIFESTS_DIR, manifests, kept=kept)
    parts = list_uri_object_generations(join_uri(root_uri, PARTS_DIR))
    return (*deleted, *_delete_unkept(root_uri, PARTS_DIR, parts, kept=named))


def _foreign_manifest(data: bytes) -> tuple[int, frozenset[str]] | None:
    """The format of a manifest of another format and the part file names it
    lists, read from each entry's `sha256` and `suffix` alone, or `None` when
    `data` is not a JSON object whose `format` is an integer other than
    `FORMAT`.

    Raises `ReleaseFormatError` when a foreign manifest's part names do not
    read."""
    try:
        payload = json.loads(data)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    version = payload.get("format")
    if not isinstance(version, int) or isinstance(version, bool) or version == FORMAT:
        return None
    try:
        return version, frozenset(
            f"{_string(entry['sha256'])}{_string(entry['suffix'])}" for entry in payload["parts"]
        )
    except (KeyError, TypeError) as exc:
        raise ReleaseFormatError(
            f"manifest of format {version} lists unreadable parts: {exc!r}"
        ) from exc


def _string(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{value!r} is not a string")
    return value


def _delete_unkept(
    root_uri: str, directory: str, listed: Mapping[str, tuple[float, str]], *, kept: Set[str]
) -> list[str]:
    """Deletes each listed object under `directory` that `kept` lacks, at its
    listed token, and returns the paths it deleted, sorted."""
    return [
        f"{directory}/{name}"
        for name in sorted(listed.keys() - kept)
        if delete_uri_if_unchanged(
            join_uri(root_uri, directory, name), expected_generation=listed[name][1]
        )
    ]


__all__ = [
    "KEEP_RELEASES",
    "KEEP_SECONDS",
    "HoldError",
    "PartWriteError",
    "PublishOutcome",
    "PublishStatus",
    "clear_hold",
    "hold_release",
    "next_activation",
    "prune_releases",
    "publish_release",
]
