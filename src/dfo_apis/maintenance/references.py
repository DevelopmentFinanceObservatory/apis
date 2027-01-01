from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TextIO, cast

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.analysis.recipes.forms import RECIPE_FORM
from dfo_apis.datasets.analysis.recipes.replay_verdict import (
    Frozen,
    Replayable,
    Settleable,
    replay_verdict,
)
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.serving.builds.frame_record import V2Frame, resolve_frame
from dfo_apis.datasets.serving.operations.store import Clock, utc_now
from dfo_apis.maintenance.job_budget import card_load_frame1_max_bytes
from dfo_apis.maintenance.upkeep import MaintenanceSettings, revoking_ids
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    LiveSnapshotReader,
    SnapshotNotFound,
    SnapshotRevoked,
    read_servable_version,
)
from dfo_data_tools.description.records.stored import (
    CONTENT_VERSION_PATTERN,
    VERSION_ID_PATTERN,
    same_version_family,
)
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import JobRefusal, failure_text, failure_trace

if TYPE_CHECKING:
    from dfo_apis.maintenance.cited_gate import CitingReference
    from dfo_apis.presentation.store.shares import ShareStore
    from dfo_data_tools.assembler.core.ports import FrameRef


class FrameReferenceDisposition(StrEnum):
    """What a card or live share slot drawing a frame pair finds of the pair, for
    `list-frame-references`. A reference takes the first member that applies, in declaration
    order, which `frame_disposition` checks in turn. A permanent disposition comes before a
    settleable one."""

    ARTIFACT_MISSING = "artifact_missing"
    """The pair cannot be drawn and nothing restores it."""
    RECIPE_MISSING = "recipe_missing"
    """A derived pair (`ops_`) apis has no recipe for, and may have no version of."""
    RECIPE_FROZEN = "recipe_frozen"
    """The runner never computes it again, so its card keeps the frame it loads."""
    RECIPE_UNMIGRATED = "recipe_unmigrated"
    """`normalise-recipes` may still bring the recipe to the canonical form."""
    ARTIFACT_EXPIRED = "artifact_expired"
    """The card load refuses the stored frame now, and a refresh restores it."""
    SERVED = "served"


_DERIVED_SPEC_PREFIX = "ops_"


type ObjectHeld = Callable[[str, str], bool]
"""Arguments are the bucket and the object name."""


def gcs_object_held(client: Any) -> ObjectHeld:
    """One metadata read per call, which downloads nothing. A failed read raises."""

    def held(bucket: str, object_name: str) -> bool:
        return client.bucket(bucket).get_blob(object_name) is not None

    return held


@dataclass(frozen=True)
class ObjectCheck:
    bucket: str
    object_name: str
    held: FrameReferenceDisposition
    gone: FrameReferenceDisposition


def frame_disposition(
    datasets: DatasetStore,
    *,
    spec_id: str,
    content_version: str,
    now: datetime,
    object_held: ObjectHeld,
) -> FrameReferenceDisposition:
    """The first `FrameReferenceDisposition` that applies to the pair at `now`.

    It judges the pair as the card load does, with revoked base versions included. A settleable
    recipe reads `recipe_unmigrated` whatever its frame's age, since the sweep settles it first.
    `object_held` is asked before a frame counts as drawable, because the bucket can delete an
    object its link still names.
    """
    judged = stored_disposition(datasets, spec_id=spec_id, content_version=content_version, now=now)
    if isinstance(judged, ObjectCheck):
        return judged.held if object_held(judged.bucket, judged.object_name) else judged.gone
    return judged


def _refused_on_admission(stored, location) -> bool:
    from dfo_apis.presentation.frames.admission import frame_refusal, recorded_frame_rows

    return (
        frame_refusal(
            location.media_type,
            size_bytes=location.size_bytes,
            rows=recorded_frame_rows(stored.version),
            frame1_max_bytes=card_load_frame1_max_bytes(),
        )
        is not None
    )


def _v2_disposition(
    frame_ref: FrameRef, found: V2Frame, *, now: datetime
) -> FrameReferenceDisposition | ObjectCheck:
    """Judge a `datasets.v2_version` pair as the card load does."""
    from dfo_apis.presentation.frames.locate import v2_location
    from dfo_data_tools.assembler.core.ports import FrameUnavailable

    buckets = {
        Tier.working: MaintenanceSettings().artifact_bucket_working,
        Tier.pinned: MaintenanceSettings().artifact_bucket_pinned,
    }
    try:
        stored, location = v2_location(
            buckets.__getitem__,
            frame_ref,
            version=found.version,
            withdrawal=found.withdrawal,
            now=now,
        )
    except FrameUnavailable as exc:
        if exc.reason == "expired":
            return FrameReferenceDisposition.ARTIFACT_EXPIRED
        return FrameReferenceDisposition.ARTIFACT_MISSING
    if _refused_on_admission(stored, location):
        return FrameReferenceDisposition.ARTIFACT_MISSING
    return ObjectCheck(
        bucket=location.bucket,
        object_name=location.object_name,
        held=FrameReferenceDisposition.SERVED,
        gone=FrameReferenceDisposition.ARTIFACT_EXPIRED,
    )


def stored_disposition(
    datasets: DatasetStore, *, spec_id: str, content_version: str, now: datetime
) -> FrameReferenceDisposition | ObjectCheck:
    """`frame_disposition` without the object read: the disposition, or the check it waits on.

    The v1 record is read first and `v2_version` only on a miss, as cards serve it. A failed keyed
    read stops the run whatever the v2 settings say, since a pair judged a v1 miss may be v2.

    Raises:
        V2RecordUnreadable: The keyed read failed.
    """
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.frames.locate import (
        drawable_frame,
    )
    from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable

    revoked_under = revoking_ids(datasets, spec_id)
    if revoked_under is None:
        return FrameReferenceDisposition.ARTIFACT_MISSING
    derived = spec_id.startswith(_DERIVED_SPEC_PREFIX)
    location = None
    try:
        stored = resolve_frame(
            lambda: read_servable_version(
                LiveSnapshotReader(store=datasets, facts_stamp=EVERY_FACTS_ROW),
                subject_id=spec_id,
                content_version=content_version,
                now=now,
                revoked_under=revoked_under,
            ),
            datasets,
            version_id=content_version,
            dataset_ids=(spec_id,),
        )
    except SnapshotNotFound:
        if not derived:
            return FrameReferenceDisposition.ARTIFACT_MISSING
    except SnapshotRevoked:
        return FrameReferenceDisposition.ARTIFACT_MISSING
    else:
        if isinstance(stored, V2Frame):
            return _v2_disposition(
                FrameRef(spec_id=spec_id, content_version=content_version), stored, now=now
            )
        with suppress(FrameUnavailable):
            location = drawable_frame(stored, now=now)
        if location is not None and _refused_on_admission(stored, location):
            return FrameReferenceDisposition.ARTIFACT_MISSING
    if not derived:
        held, gone = FrameReferenceDisposition.SERVED, FrameReferenceDisposition.ARTIFACT_EXPIRED
    else:
        record = LiveRecipeStore(store=datasets).read_recipe(
            spec_id=spec_id, content_version=content_version
        )
        if record is None:
            return FrameReferenceDisposition.RECIPE_MISSING
        match replay_verdict(record.body):
            case Frozen():
                held = FrameReferenceDisposition.RECIPE_FROZEN
                gone = FrameReferenceDisposition.ARTIFACT_MISSING
            case Settleable():
                return FrameReferenceDisposition.RECIPE_UNMIGRATED
            case Replayable():
                held = FrameReferenceDisposition.SERVED
                gone = FrameReferenceDisposition.ARTIFACT_EXPIRED
    if location is None:
        return gone
    return ObjectCheck(
        bucket=location.bucket, object_name=location.object_name, held=held, gone=gone
    )


type FramePair = tuple[str, str]
"""`(spec_id, content_version)`."""


_ACCEPTED_SPEC_ID = re.compile(VERSION_ID_PATTERN)


_ACCEPTED_CONTENT_VERSION = re.compile(CONTENT_VERSION_PATTERN)


def accepted_reference(value: str) -> tuple[FramePair, FrameReferenceDisposition]:
    """Parse `--accept SPEC_ID@CONTENT_VERSION=DISPOSITION`. Both ids follow the stored grammar and
    one family, so a second entry run into this one is refused.

    Raises:
        ValueError: `value` names no valid pair, or its disposition is unknown or `served`.
    """
    pair, _, named = value.rpartition("=")
    spec_id, _, content_version = pair.partition("@")
    if not (
        _ACCEPTED_SPEC_ID.fullmatch(spec_id)
        and _ACCEPTED_CONTENT_VERSION.fullmatch(content_version)
    ):
        raise JobRefusal(
            f"{value!r} is not SPEC_ID@CONTENT_VERSION=DISPOSITION with a spec id matching "
            f"{VERSION_ID_PATTERN} and a content version matching {CONTENT_VERSION_PATTERN}"
        )
    if not same_version_family(id=spec_id, content_version=content_version):
        raise JobRefusal(f"{value!r} pairs a spec id and a content version of different families")
    try:
        disposition = FrameReferenceDisposition(named)
    except ValueError:
        raise JobRefusal(f"{value!r} names no disposition {named!r}") from None
    if disposition is FrameReferenceDisposition.SERVED:
        raise JobRefusal(f"{value!r} accepts served, which passes unaccepted")
    return (spec_id, content_version), disposition


def accepted_references(values: Sequence[str]) -> dict[FramePair, FrameReferenceDisposition]:
    """Raises:
    ValueError: A flag is malformed, or two name one pair.
    """
    accepted: dict[FramePair, FrameReferenceDisposition] = {}
    for value in values:
        pair, disposition = accepted_reference(value)
        if pair in accepted:
            raise JobRefusal(f"--accept names {pair[0]}@{pair[1]} twice")
        accepted[pair] = disposition
    return accepted


REFERENCE_GATE_ACCEPTS = "REFERENCE_GATE_ACCEPTS"
"""Set by the job's definition."""


REFERENCE_GATE_ACCEPTS_URI = "REFERENCE_GATE_ACCEPTS_URI"
"""`gs://bucket/object#GENERATION`, for a list past Cloud Run's 32 KiB cap on one variable. The
generation pins the bytes, so the list changes only when the job's definition does.
"""


def _refuse_unsafe_characters(text: str) -> None:
    """Refuse, in comment lines too, a `\r` not followed by `\n`, a control character other
    than `\n`, `\r` and `\t`, a format character (Unicode category Cf, the byte order mark
    among them), a line or paragraph separator, and a space separator other than U+0020, any
    of which could hide an entry or a comment's end from a reader of the list. `text` has its
    `\r\n` pairs already turned into `\n`.

    Raises:
        ValueError: Naming the character and its line and column.
    """
    for line_number, line in enumerate(text.split("\n"), start=1):
        for column, char in enumerate(line, start=1):
            if char in " \t":
                continue
            if unicodedata.category(char) in {"Cc", "Cf", "Zl", "Zp", "Zs"}:
                raise JobRefusal(
                    f"U+{ord(char):04X} at line {line_number} column {column}; entries are "
                    "separated by U+0020 spaces, tabs and newlines alone"
                )


def reference_gate_accepts(value: str) -> dict[FramePair, FrameReferenceDisposition]:
    """The exceptions `value` has, each read as an `--accept` of `list-frame-references`
    (`accepted_references`). Each `\r\n` is read as `\n` and lines are split on `\n`. A line
    whose first character other than a space or tab is `#` is a comment, and entries on a line
    are separated by spaces and tabs. An empty or blank value accepts nothing.

    Raises:
        ValueError: A character `_refuse_unsafe_characters` refuses, an entry that is
            malformed, or two naming one pair.
    """
    text = value.replace("\r\n", "\n")
    _refuse_unsafe_characters(text)
    entries = [
        entry
        for line in text.split("\n")
        if not line.lstrip(" \t").startswith("#")
        for entry in line.replace("\t", " ").split(" ")
        if entry
    ]
    return accepted_references(entries)


class ReferenceGateAcceptsUnreadable(Exception):
    def __init__(self, uri: str, cause: Exception) -> None:
        super().__init__(f"{uri} could not be read: {failure_text(cause)}")


class AcceptsObject(NamedTuple):
    accepts: dict[FramePair, FrameReferenceDisposition]
    generation: int
    sha256: str


_GENERATION = re.compile(r"[1-9][0-9]*")


def reference_gate_accepts_object(uri: str) -> AcceptsObject:
    """The exceptions in the object generation `uri` pins. A later generation is never read.

    Raises:
        ValueError: `uri` names no pinned object, or the text is malformed.
        ReferenceGateAcceptsUnreadable: The read fails or the bytes are not UTF-8.
    """
    location, marker, generation = uri.rpartition("#")
    if not marker or not _GENERATION.fullmatch(generation):
        raise JobRefusal(f"{uri!r} pins no generation; name gs://bucket/object#GENERATION")
    try:
        target = _gcs_object(location)
    except ValueError as exc:
        raise JobRefusal(f"{uri}: {failure_text(exc)}") from None
    try:
        held = (
            storage_client()
            .bucket(target.bucket)
            .blob(target.name, generation=int(generation))
            .download_as_bytes()
        )
        text = held.decode("utf-8")
    except Exception as exc:
        raise ReferenceGateAcceptsUnreadable(uri, exc) from exc
    try:
        accepts = reference_gate_accepts(text)
    except ValueError as exc:
        raise JobRefusal(f"{uri}: {failure_text(exc)}") from exc
    return AcceptsObject(
        accepts=accepts, generation=int(generation), sha256=hashlib.sha256(held).hexdigest()
    )


DEFAULT_FRAME_REFERENCE_OBJECT_CHECKS = 16


class FrameReferenceSettings(BaseSettings):
    """How many Cloud Storage metadata reads `list-frame-references` and `reference-gate` hold
    open at once."""

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    frame_reference_object_checks: int = Field(default=DEFAULT_FRAME_REFERENCE_OBJECT_CHECKS, ge=1)


def run_list_frame_references(
    *,
    datasets: DatasetStore,
    presentation: DatasetStore,
    accept: Mapping[FramePair, FrameReferenceDisposition],
    object_held: ObjectHeld,
    out: TextIO,
    now: Clock = utc_now,
    page_size: int = 500,
    object_checks: int = DEFAULT_FRAME_REFERENCE_OBJECT_CHECKS,
) -> int:
    """Write one JSON line per live reference to a frame pair, then totals.

    Returns 1 when a reference is neither `served` nor accepted in the disposition it takes now.
    References are read in one Presentation snapshot, which closes before any pair is judged, so the
    list is of one instant and no transaction waits on a store or Cloud Storage read. A slot whose
    check serves another frame than its revision records takes two lines, served first.
    """
    with tempfile.TemporaryFile("w+", encoding="utf-8") as scratch:
        pairs = _scan_references(presentation, scratch=scratch, page_size=page_size)
        dispositions = _judge_pairs(
            datasets, pairs=pairs, now=now(), object_held=object_held, object_checks=object_checks
        )
        totals = dict.fromkeys(FrameReferenceDisposition, 0)
        counts = {"card": 0, "share": 0}
        refused = 0
        matched: set[FramePair] = set()
        scratch.seek(0)
        for read in scratch:
            line = json.loads(read)
            pair = (line["spec_id"], line["content_version"])
            disposition = dispositions[pair]
            out.write(json.dumps({**line, "disposition": disposition.value}, sort_keys=True) + "\n")
            totals[disposition] += 1
            counts[line["kind"]] += 1
            if disposition is FrameReferenceDisposition.SERVED:
                continue
            if accept.get(pair) is disposition:
                matched.add(pair)
            else:
                refused += 1
    references = counts["card"] + counts["share"]
    out.write(
        json.dumps(
            {
                "totals": {disposition.value: count for disposition, count in totals.items()},
                "references": references,
            },
            sort_keys=True,
        )
        + "\n"
    )
    out.flush()
    emit(
        "datasets_frame_references_listed",
        sys.stderr,
        severity="ERROR" if refused else "INFO",
        references=references,
        cards=counts["card"],
        share_slots=counts["share"],
        accepted=sorted(f"{pair[0]}@{pair[1]}={accept[pair].value}" for pair in matched),
        accepts_unmatched=sorted(
            f"{pair[0]}@{pair[1]}={disposition.value}"
            for pair, disposition in accept.items()
            if pair not in matched
        ),
        refused=refused,
        **{disposition.value: count for disposition, count in totals.items()},
    )
    return 1 if refused else 0


def _scan_references(
    presentation: DatasetStore,
    *,
    scratch: TextIO,
    page_size: int,
) -> dict[FramePair, None]:
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.store.revisions import frame_heads, read_snapshot
    from dfo_apis.presentation.store.shares import live_share_frames

    pairs: dict[FramePair, None] = {}

    def write(line: dict[str, object]) -> None:
        scratch.write(json.dumps(line) + "\n")
        pairs[(cast(str, line["spec_id"]), cast(str, line["content_version"]))] = None

    with read_snapshot(presentation) as tx:
        for head in frame_heads(tx, page_size=page_size):
            write(
                {
                    "kind": "card",
                    "id": head.component_id,
                    "revision": head.revision,
                    "spec_id": head.spec_id,
                    "content_version": head.content_version,
                }
            )
        for slot in live_share_frames(tx, page_size=page_size):
            recorded = (slot.spec_id, slot.content_version)
            served = (
                recorded
                if slot.checked is None
                else (slot.checked.spec_id, slot.checked.content_version)
            )
            for spec_id, content_version in dict.fromkeys((served, recorded)):
                write(
                    {
                        "kind": "share",
                        "id": slot.share_id,
                        "revision": slot.revision,
                        "slot": slot.slot,
                        "spec_id": spec_id,
                        "content_version": content_version,
                    }
                )
    return pairs


def reference_citers(
    presentation: DatasetStore, datasets: DatasetStore, *, page_size: int = 500
) -> list[CitingReference]:
    """The live references the cited-frames gate and backfill read, one per distinct pair and
    holder.

    A slot's holder owns the `hold` row only while the slot pass keeps the slot, since a settle
    otherwise ends that holder's rows; such a reference names no holder and needs
    `CITED_FRAMES_HOLDER`. A slot serving another frame than its revision records also cites the
    recorded one, which a read draws `stale` when the served one cannot be drawn.
    """
    # The cited-frames gate and backfill read these alone, so their modules load here.
    from dfo_apis.datasets.serving.builds.keeping import Holder
    from dfo_apis.datasets.serving.builds.share_holds import slot_holder, slot_pass_keeps
    from dfo_apis.maintenance.cited_gate import CitingReference
    from dfo_apis.presentation.store.revisions import frame_heads, read_snapshot
    from dfo_apis.presentation.store.shares import live_share_frames

    with read_snapshot(presentation) as tx:
        heads = list(frame_heads(tx, page_size=page_size))
        slots = list(live_share_frames(tx, page_size=page_size))
    citers: dict[CitingReference, None] = {}
    for head in heads:
        pair = (head.spec_id, head.content_version)
        citers[CitingReference(pair, Holder(kind="component", id=head.component_id))] = None
    for slot in slots:
        recorded = (slot.spec_id, slot.content_version)
        served = (
            recorded
            if slot.checked is None
            else (slot.checked.spec_id, slot.checked.content_version)
        )
        kept = slot_pass_keeps(datasets, dataset_id=slot.spec_id, version_id=slot.content_version)
        holder = slot_holder(slot.share_id, slot.slot) if kept else None
        citers[CitingReference(served, holder, shown=True)] = None
        if served != recorded:
            component = Holder(kind="component", id=slot.component_id)
            citers[CitingReference(recorded, component)] = None
    return list(citers)


def _judge_pairs(
    datasets: DatasetStore,
    *,
    pairs: Iterable[FramePair],
    now: datetime,
    object_held: ObjectHeld,
    object_checks: int,
) -> dict[FramePair, FrameReferenceDisposition]:
    """A failed object read raises and cancels the reads not yet started."""
    stored = {
        pair: stored_disposition(datasets, spec_id=pair[0], content_version=pair[1], now=now)
        for pair in pairs
    }
    objects = list(
        dict.fromkeys(
            (judged.bucket, judged.object_name)
            for judged in stored.values()
            if isinstance(judged, ObjectCheck)
        )
    )
    executor = ThreadPoolExecutor(max_workers=object_checks)
    try:
        held = dict(zip(objects, executor.map(lambda key: object_held(*key), objects), strict=True))
    finally:
        executor.shutdown(cancel_futures=True)
    return {
        pair: (
            (judged.held if held[(judged.bucket, judged.object_name)] else judged.gone)
            if isinstance(judged, ObjectCheck)
            else judged
        )
        for pair, judged in stored.items()
    }


def unswept_recipes(datasets: DatasetStore, *, page_size: int = 500) -> list[FramePair]:
    """Every stored recipe row that `normalise-recipes` may still settle, drawn by a card or not,
    since a derived root nested in another recipe is read only through it.
    """
    form = json.dumps(RECIPE_FORM)
    unswept: list[FramePair] = []
    after: tuple[object, str, str] | None = None
    while True:
        with datasets.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT recorded_at, subject_id, content_version, recipe "
                "FROM datasets.frame_recipe "
                "WHERE (recipe -> 'schema_version' = %s::jsonb) IS NOT TRUE "
                + (
                    ""
                    if after is None
                    else "AND (recorded_at, subject_id, content_version) > (%s, %s, %s) "
                )
                + "ORDER BY recorded_at, subject_id, content_version LIMIT %s",
                (form, *(after or ()), page_size),
            )
        unswept.extend(
            (str(row["subject_id"]), str(row["content_version"]))
            for row in rows
            if isinstance(replay_verdict(row["recipe"]), Settleable)
        )
        if len(rows) < page_size:
            return unswept
        last = rows[-1]
        after = (last["recorded_at"], str(last["subject_id"]), str(last["content_version"]))


def run_reference_gate(
    *,
    datasets: DatasetStore,
    presentation: DatasetStore,
    accept: Mapping[FramePair, FrameReferenceDisposition],
    object_held: ObjectHeld,
    out: TextIO,
    now: Clock = utc_now,
    object_checks: int = DEFAULT_FRAME_REFERENCE_OBJECT_CHECKS,
) -> int:
    """Return 0 when the reference listing passes and every unswept recipe row is accepted as
    `recipe_unmigrated`, else 1.

    A deploy that turns on strict recipe reads waits on this.
    """
    listed = run_list_frame_references(
        datasets=datasets,
        presentation=presentation,
        accept=accept,
        object_held=object_held,
        out=out,
        now=now,
        object_checks=object_checks,
    )
    unswept = unswept_recipes(datasets)
    unmigrated = FrameReferenceDisposition.RECIPE_UNMIGRATED
    refused = [pair for pair in unswept if accept.get(pair) is not unmigrated]
    for spec_id, content_version in refused:
        emit(
            "datasets_reference_gate_unswept",
            sys.stderr,
            severity="ERROR",
            spec_id=spec_id,
            content_version=content_version,
        )
    failed = bool(listed or refused)
    emit(
        "datasets_reference_gate",
        sys.stderr,
        severity="ERROR" if failed else "INFO",
        references_passed=listed == 0,
        unswept=len(unswept),
        unswept_accepted=len(unswept) - len(refused),
        unswept_refused=len(refused),
    )
    return 1 if failed else 0


@dataclass(frozen=True)
class GcsObject:
    bucket: str
    name: str


_GCS_SCHEME = "gs://"


FRAME_REFERENCES_MEDIA_TYPE = "application/x-ndjson"


def references_out(value: str) -> Path | GcsObject:
    """Raises:
    ValueError: A `gs://` URI names no bucket or no object.
    """
    if not value.startswith(_GCS_SCHEME):
        return Path(value)
    return _gcs_object(value)


def _gcs_object(value: str) -> GcsObject:
    """Raises:
    ValueError: `value` is no `gs://` URI, or names no bucket or no object.
    """
    bucket, _, name = value.removeprefix(_GCS_SCHEME).partition("/")
    if not value.startswith(_GCS_SCHEME) or not bucket or not name or name.endswith("/"):
        raise JobRefusal(f"{value!r} names no gs://bucket/object")
    return GcsObject(bucket=bucket, name=name)


def storage_client() -> Any:
    from google.cloud import storage

    return storage.Client()


def artifact_objects() -> ObjectHeld:
    return gcs_object_held(storage_client())


def list_frame_references(accept: Sequence[str], out: str | None) -> int:
    """List frame references to stdout, a new local file or a new `gs://` object.

    Every target is written only after every reference is read, so a failed read writes nothing and
    a failed copy deletes the local file it began. Any failure exits 2.
    """
    return _listed(
        task="list-frame-references",
        accepted=lambda: accepted_references(accept),
        out=out,
        run=run_list_frame_references,
    )


def reference_gate() -> int:
    """`run_reference_gate` from the job's settings. It takes no argument, so an execution can run
    nothing else, and it writes to no store or bucket. Any failure exits 2 before judging
    anything.
    """
    return _listed(
        task="reference-gate",
        accepted=_reference_gate_accepted,
        out=None,
        run=run_reference_gate,
    )


def _reference_gate_accepted() -> dict[FramePair, FrameReferenceDisposition]:
    """The exceptions of both the variable and the object. A pair both name must take one
    disposition.

    Raises:
        ValueError: An entry is malformed or names a pair twice or in two dispositions.
        ReferenceGateAcceptsUnreadable: The object cannot be read.
    """
    try:
        accepted = reference_gate_accepts(os.environ.get(REFERENCE_GATE_ACCEPTS, ""))
    except ValueError as exc:
        raise JobRefusal(f"{REFERENCE_GATE_ACCEPTS}: {failure_text(exc)}") from exc
    uri = os.environ.get(REFERENCE_GATE_ACCEPTS_URI, "").strip()
    if not uri:
        return accepted
    held = reference_gate_accepts_object(uri)
    united = dict(accepted)
    for pair, disposition in held.accepts.items():
        if united.setdefault(pair, disposition) is not disposition:
            raise JobRefusal(
                f"{uri}: {pair[0]}@{pair[1]}={disposition} names a pair "
                f"{REFERENCE_GATE_ACCEPTS} accepts as {united[pair]}"
            )
    emit(
        "datasets_reference_gate_accepts",
        sys.stderr,
        uri=uri,
        generation=held.generation,
        sha256=held.sha256,
        from_environment=len(accepted),
        from_object=len(held.accepts),
    )
    return united


def _listed(
    *,
    task: str,
    accepted: Callable[[], Mapping[FramePair, FrameReferenceDisposition]],
    out: str | None,
    run: Callable[..., int],
) -> int:
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.store import provider as presentation_provider

    try:
        exceptions = accepted()
        object_checks = FrameReferenceSettings().frame_reference_object_checks
        target = None if out is None else references_out(out)
        if isinstance(target, Path) and target.exists():
            raise FileExistsError(f"{target} exists; name a new file")
        with ExitStack() as stack:
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "references"
            with ExitStack() as stores:
                datasets = LiveDatasetStore(connections=shared_pool())
                stores.callback(close_shared_pool)
                presentation = LiveDatasetStore(connections=presentation_provider.shared_pool())
                stores.callback(presentation_provider.close_shared_pool)
                with scratch.open("x", encoding="utf-8") as lines:
                    code = run(
                        datasets=datasets,
                        presentation=presentation,
                        accept=exceptions,
                        object_held=artifact_objects(),
                        out=lines,
                        object_checks=object_checks,
                    )
            if target is None:
                with scratch.open(encoding="utf-8") as lines:
                    shutil.copyfileobj(lines, sys.stdout)
                sys.stdout.flush()
            elif isinstance(target, Path):
                with scratch.open("rb") as lines:
                    file = target.open("xb")
                    try:
                        with file:
                            shutil.copyfileobj(lines, file)
                    except BaseException:
                        target.unlink()
                        raise
            else:
                upload_references(target, scratch)
    except Exception as exc:
        emit(
            "datasets_maintenance_failed",
            sys.stderr,
            severity="ERROR",
            task=task,
            error=failure_text(exc),
            error_type=type(exc).__name__,
            traceback=failure_trace(exc),
        )
        return 2
    return code


class ReferencesObjectTaken(Exception):
    """The `gs://` object already exists with other bytes."""

    def __init__(self, target: GcsObject) -> None:
        super().__init__(
            f"gs://{target.bucket}/{target.name} already holds another list; name a new object"
        )


_UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024
"""A multiple of 256 KiB, as resumable uploads require; one chunk is in memory at a time."""


def upload_references(target: GcsObject, source: Path) -> None:
    """Create `target` from `source`, only when no object has its name.

    An existing object is accepted when its CRC32C matches, since the client retries an upload whose
    first attempt may have landed.

    Raises:
        ReferencesObjectTaken: The object has other bytes.
    """
    import base64

    import google_crc32c
    from google.api_core.exceptions import PreconditionFailed

    bucket = storage_client().bucket(target.bucket)
    blob = bucket.blob(target.name)
    blob.chunk_size = _UPLOAD_CHUNK_BYTES
    try:
        with source.open("rb") as file:
            blob.upload_from_file(
                file, content_type=FRAME_REFERENCES_MEDIA_TYPE, if_generation_match=0
            )
    except PreconditionFailed:
        checksum = google_crc32c.Checksum()
        with source.open("rb") as file:
            for chunk in iter(lambda: file.read(_UPLOAD_CHUNK_BYTES), b""):
                checksum.update(chunk)
        held = bucket.get_blob(target.name)
        sent = base64.b64encode(checksum.digest()).decode("ascii")
        if held is None or held.crc32c != sent:
            raise ReferencesObjectTaken(target) from None


def run_take_down_share(*, share_store: ShareStore, share_id: str) -> None:
    """Take the share down as its owner's delete does."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.store.shares import ShareNotFound

    try:
        share_store.delete_share(share_id=share_id)
    except ShareNotFound:
        emit("presentation_share_take_down_not_found", share_id=share_id)
        return
    emit("presentation_share_taken_down", share_id=share_id)


def _take_down_mapped_share(presentation: DatasetStore, share_id: str) -> None:
    from dfo_apis.presentation.components.withdraw import release_withdrawal
    from dfo_apis.presentation.store import v2_components

    with presentation.transaction() as tx:
        v2_components.lock_legacy(tx, [share_id])
        page = tx.fetch_one(
            "SELECT c.id, c.state_seq, c.withdrawn_at FROM presentation.v2_component_map m "
            "JOIN presentation.v2_component c ON c.id = m.comp_id "
            "WHERE m.old_id = %s AND m.kind = 'share' FOR NO KEY UPDATE OF c",
            (share_id,),
        )
        if page is None:
            # A slot can move before its page is mapped. Preserve independent v2 cards.
            tx.execute(
                "UPDATE presentation.share SET deleted_at = now() "
                "WHERE id = %s AND deleted_at IS NULL",
                (share_id,),
            )
            v2_components.record_legacy_share_withdrawal(tx, share_id)
            return
        component_id = cast(str, page["id"])
        if page["withdrawn_at"] is None:
            v2_components.record_withdrawal(
                tx,
                component_id=component_id,
                state_seq=cast(int, page["state_seq"]) + 1,
                cause="share_taken_down",
                by="operator",
                tags=(share_id, component_id),
            )
    # A retry must finish releasing `hold` rows even if the withdrawal already committed.
    try:
        release_withdrawal(
            presentation=presentation,
            datasets=LiveDatasetStore(connections=shared_pool()),
            component_id=component_id,
        )
    finally:
        close_shared_pool()


def take_down_share(share_id: str) -> int:
    from dfo_apis.presentation.store import provider as presentation_provider
    from dfo_apis.presentation.store.ids import SHARE_ID_PATTERN
    from dfo_apis.presentation.store.shares import LiveShareStore
    from dfo_apis.presentation.store.v2_components import component_of_share_code
    from dfo_data_tools.assembler.core.ports import EditConflict

    if not SHARE_ID_PATTERN.fullmatch(share_id):
        emit(
            "presentation_share_take_down_refused",
            severity="ERROR",
            share_id=share_id,
            reason=f"not a share id ({SHARE_ID_PATTERN.pattern})",
        )
        return 1
    presentation = LiveDatasetStore(connections=presentation_provider.shared_pool())
    try:
        with presentation.transaction() as tx:
            page = component_of_share_code(tx, share_id)
        if page is not None:
            emit(
                "presentation_share_take_down_refused",
                severity="ERROR",
                share_id=share_id,
                reason=f"the code of a v2 page, which `admin withdraw {page}` takes down",
            )
            return 1
        run_take_down_share(share_store=LiveShareStore(store=presentation), share_id=share_id)
    except EditConflict:
        _take_down_mapped_share(presentation, share_id)
        emit("presentation_share_taken_down", share_id=share_id)
    finally:
        presentation_provider.close_shared_pool()
    return 0


_TEXT_LEFT = """
    s.deleted_at IS NOT NULL AND (
        s.title IS NOT NULL OR s.payload IS NOT NULL OR (s.owner IS NULL AND EXISTS (
            SELECT 1 FROM presentation.v2_component_map m
            JOIN presentation.v2_component c ON c.id = m.comp_id AND c.owner IS NULL
            JOIN presentation.v2_component_revision r ON r.component_id = c.id
            WHERE ((m.kind = 'share' AND m.old_id = s.id)
                OR (m.kind = 'slot' AND m.authority = 'v1' AND starts_with(m.old_id, s.id || ':')))
              AND r.editing_state ?| ARRAY['title', 'text', 'legacy_payload']
        ))
    )
"""


def erase_taken_down_shares(apply: bool) -> int:
    """Erase the text of shares taken down before the store's triggers did, or count them."""
    from dfo_apis.presentation.store import provider as presentation_provider

    presentation = LiveDatasetStore(connections=presentation_provider.shared_pool())
    try:
        with presentation.transaction() as tx:
            if apply:
                found = len(
                    tx.fetch_all(
                        "UPDATE presentation.share s SET deleted_at = s.deleted_at WHERE "
                        + _TEXT_LEFT
                        + " RETURNING s.id"
                    )
                )
            else:
                row = tx.fetch_one(
                    "SELECT count(*) AS n FROM presentation.share s WHERE " + _TEXT_LEFT
                )
                assert row is not None
                found = cast(int, row["n"])
        emit("presentation_taken_down_shares_erased", shares=found, applied=apply)
    finally:
        presentation_provider.close_shared_pool()
    return 0
