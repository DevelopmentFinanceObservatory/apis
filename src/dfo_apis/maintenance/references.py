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
from dfo_apis.maintenance.frame1_backfill import card_load_frame1_max_bytes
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
    """The pair cannot be drawn and nothing restores it: no version row holds a dataset pair,
    it or its base version is revoked under its id or a served id bound to it, its id is
    quarantined, its stored frame passes the card load's admission bounds
    (`frame_store.frame_refusal`), which a refresh of the same rows meets again, or it is a
    derived pair whose stored frame the card load refuses and whose recipe is `Frozen`
    (`replay_verdict`)."""
    RECIPE_MISSING = "recipe_missing"
    """A derived pair (`ops_`) apis holds no recipe for, and may hold no version of. The card
    load refuses an unpublished one as `ops_unsupported` until it is published, and a publish
    from the bucket restores the version and its recipe both."""
    RECIPE_FROZEN = "recipe_frozen"
    """A derived pair whose recipe the runner never computes again (`replay_verdict.Frozen`),
    so its card keeps the frame it loads."""
    RECIPE_UNMIGRATED = "recipe_unmigrated"
    """A derived pair whose recipe `normalise-recipes` may still bring to the canonical form
    (`replay_verdict.Settleable`)."""
    ARTIFACT_EXPIRED = "artifact_expired"
    """A pair whose stored frame the card load refuses now (`frame_store.drawable_frame`), such
    as one past working retention, or a derived pair apis holds no version of whose recipe the
    runner replays, and that a refresh restores: a dataset refresh renders or builds it again,
    and a derived replay computes it again."""
    SERVED = "served"
    """Every other pair: a dataset pair whose stored frame loads, or a derived pair whose
    stored frame loads and whose recipe the runner replays (`replay_verdict.Replayable`)."""


_DERIVED_SPEC_PREFIX = "ops_"


type ObjectHeld = Callable[[str, str], bool]
"""Whether a bucket, the first argument, holds the object the second names."""


def gcs_object_held(client: Any) -> ObjectHeld:
    """`ObjectHeld` read from Cloud Storage with `client`, one metadata read per call, which
    downloads nothing. A failed read raises."""

    def held(bucket: str, object_name: str) -> bool:
        return client.bucket(bucket).get_blob(object_name) is not None

    return held


@dataclass(frozen=True)
class ObjectCheck:
    """A pair whose disposition waits on one metadata read: `held` when the bucket `bucket`
    has `object_name`, else `gone`."""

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

    The version is read as every read of a pair reads it (`read_servable_version`), under the ids
    whose revocation withdraws it (`revoking_ids`), so a revoked version or base version cannot be
    drawn. A derived pair apis has no version of is judged by its recipe row alone, as a pair
    whose frame the load refuses, so it is `recipe_missing` when apis has no recipe for it
    either, since a publish from the bucket restores the version with its recipe. A stored frame
    is judged by the card load's
    rule (`dfo_apis.presentation.frames.locate.drawable_frame`), for a dataset and a derived pair alike,
    and is `artifact_missing` when the load's admission check refuses it
    (`dfo_apis.presentation.frames.admission.frame_refusal`) on its recorded size or the rows its version
    records. A published frame records no rows, and the publish door bounds its rows as the load
    does.
    A pair is derived when its `spec_id` starts `ops_`, the prefix of an op-spec hash id, and its
    stored recipe is judged by the runner's rule (`replay_verdict`), which reads any body and
    raises nothing. A recipe the sweep can still settle (`Settleable`) reads `recipe_unmigrated`
    whatever its frame's age, since the sweep settles it first; after the sweep it reads
    `artifact_expired` when its frame has aged out. A frame the rule finds is read as the load
    fetches it only once `object_held` finds its object in its bucket, a metadata read, so a
    link whose object the bucket deleted loads nothing, as at the load. No read is made when
    the disposition is the same either way. A superseded recipe row still has its pair's
    recipe.
    """
    judged = stored_disposition(datasets, spec_id=spec_id, content_version=content_version, now=now)
    if isinstance(judged, ObjectCheck):
        return judged.held if object_held(judged.bucket, judged.object_name) else judged.gone
    return judged


def _refused_on_admission(stored, location) -> bool:
    """Whether the card load's admission check refuses the frame at `location` on its
    recorded size or the rows its version records."""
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
    """The disposition of a pair whose frame `datasets.v2_version` records (`found`), judged as
    the card load judges it (`dfo_apis.presentation.frames.locate.v2_location`): a withdrawn
    or replaced version, or one with no manifest or Parquet, is `artifact_missing`, an unkept
    version past its `expires_at` is `artifact_expired`, and any other waits on the object at
    the tier `keeping.file_location` gives, `served` when the bucket has it, else
    `artifact_expired`. The bucket names come from `MaintenanceSettings`."""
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
    """`frame_disposition` read from the dataset store alone: the disposition, or the object
    read it waits on and the disposition each answer gives.

    The pair's record is found as the card load finds it (`frame_record.resolve_frame`): the
    v1 record first, and the `datasets.v2_version` row only on a v1 miss, so a pair both stores
    record is judged by its v1 record, as cards serve it. The read is strict: a failed keyed read
    stops the run naming the version whatever the v2 settings say, since a pair judged a v1 miss
    may be a v2 version.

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
            strict=True,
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
"""A frame pair, `(spec_id, content_version)`."""


_ACCEPTED_SPEC_ID = re.compile(VERSION_ID_PATTERN)


_ACCEPTED_CONTENT_VERSION = re.compile(CONTENT_VERSION_PATTERN)


def accepted_reference(value: str) -> tuple[FramePair, FrameReferenceDisposition]:
    """An `--accept SPEC_ID@CONTENT_VERSION=DISPOSITION` of `list-frame-references`: the pair
    and the one disposition the owner accepted it in. The spec id and content version follow
    the stored description's grammar (`dfo_data_tools.description.records.stored.VERSION_ID_PATTERN` and
    `CONTENT_VERSION_PATTERN`) and belong to one family (`same_version_family`), so a flag
    form, a comment or a second entry run into this one is refused.

    Raises:
        ValueError: `value` names no pair in that grammar, a pair of two families, or a
            disposition that is not one or is `served`.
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
    """The `--accept` flags of `list-frame-references`, by pair (`accepted_reference`).

    Raises:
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
"""The environment variable `reference-gate` reads its exceptions from, which the job's own
definition sets, in the text form `reference_gate_accepts` reads."""


REFERENCE_GATE_ACCEPTS_URI = "REFERENCE_GATE_ACCEPTS_URI"
"""The environment variable naming the object `reference-gate` also reads its exceptions from,
for a list past Cloud Run's 32 KiB cap on one variable's value, as
`gs://bucket/object#GENERATION`. The generation pins the bytes, so the list changes only when
the job's definition names another. The object holds the text form `reference_gate_accepts`
reads, in UTF-8."""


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
    """The object `REFERENCE_GATE_ACCEPTS_URI` names could not be read as UTF-8 text."""

    def __init__(self, uri: str, cause: Exception) -> None:
        super().__init__(f"{uri} could not be read: {failure_text(cause)}")


class AcceptsObject(NamedTuple):
    """The exceptions a pinned object has, with the generation read and its bytes' SHA-256."""

    accepts: dict[FramePair, FrameReferenceDisposition]
    generation: int
    sha256: str


_GENERATION = re.compile(r"[1-9][0-9]*")


def reference_gate_accepts_object(uri: str) -> AcceptsObject:
    """The exceptions listed in the object generation pinned by `uri`, as
    `gs://bucket/object#GENERATION` (`reference_gate_accepts`), read with the runtime
    identity's default credentials. A later generation of the object is never read.

    Raises:
        ValueError: `uri` pins no generation or names no `gs://bucket/object`, or the text is
            malformed. The message names `uri`.
        ReferenceGateAcceptsUnreadable: The read fails, as when the pinned generation is gone,
            or the bytes are not UTF-8.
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
    """Write one JSON line to `out` per live reference to a frame pair, then one line of
    totals, and return 1 when a reference is neither `served` nor accepted, else 0.

    The references are each card's latest revision drawing a frame
    (`dfo_apis.presentation.store.revisions.frame_heads`), then each slot naming a frame in the latest
    revision of each live share not taken down (`dfo_apis.presentation.store.shares.live_share_frames`):
    the frame the slot's newest-data check serves now, else the frame its revision records, then
    the recorded frame when the check serves another, since the slot falls back to it when a
    check fails, so such a slot takes two lines, the served frame first. Every page of both is
    read in one Presentation snapshot (`dfo_apis.presentation.store.revisions.read_snapshot`), so the list is
    the references of one instant and a write landing during the read changes none of it.

    The run writes each reference to a scratch file as it reads it and closes the snapshot
    before it judges a pair, so the transaction waits on no dataset store or Cloud Storage
    read. It then judges each distinct pair once (`frame_disposition`), at one instant, reading
    the dataset store a pair at a time and each distinct object once with `object_held`, at
    most `object_checks` reads at a time. Once every pair is judged it writes each line to
    `out` in the order it read the references, so no line reaches `out` before the snapshot
    closes, and the run has the distinct pairs and objects, never the list. A caller that
    writes the list elsewhere passes a scratch file and copies it once the run returns.

    A card line contains exactly `kind` (`card`), `id`, `revision`, `spec_id`,
    `content_version` and `disposition`; a share line adds `slot`, with `id` and `revision` the
    share's. The closing line is `{"totals": {disposition: count, ...}, "references": count}`,
    with every disposition listed. A reference is accepted when `accept`
    has its pair with the disposition it takes now, so a pair accepted in one disposition
    fails the run once it takes another. One `datasets_frame_references_listed` summary line
    goes to stderr."""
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
    """Write each reference `run_list_frame_references` lists to `scratch` as one JSON line
    without its disposition, read in one Presentation snapshot, and return the distinct pairs
    in the order first read."""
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


def reference_pairs(presentation: DatasetStore, *, page_size: int = 500) -> list[FramePair]:
    """The distinct frame pairs the live references `run_list_frame_references` lists name:
    each card's latest revision drawing a frame and each live share slot's served and recorded
    frames, read in one Presentation snapshot, in the order first read."""
    with open(os.devnull, "w", encoding="utf-8") as discard:
        return list(_scan_references(presentation, scratch=discard, page_size=page_size))


def reference_citers(
    presentation: DatasetStore, datasets: DatasetStore, *, page_size: int = 500
) -> list[CitingReference]:
    """The live references the cited-frames gate and backfill read, one per distinct pair and
    holder, with the holder that owns the reference's `hold` row, in the order first read. The
    rows are read in one Presentation snapshot, which closes before `datasets` is read.

    - A card's latest revision drawing a frame cites it under the card's `component` holder.
    - A live share slot cites the frame it serves: its check's, else the frame its card
      revision records. The slot's holder (`share_holds.slot_holder`) owns that `hold` row
      only while the slot pass keeps the slot (`share_holds.slot_pass_keeps` over the card's
      frame, the predicate `slot_pass.settle_slot` keeps by); otherwise a settle ends every
      `hold` row of that holder, so the reference names no holder and needs
      `CITED_FRAMES_HOLDER`. Either way it is `CitingReference.shown`.
    - A slot whose served frame is not the frame its card revision records also cites the
      recorded frame, under the card's `component` holder: a read draws it `stale` when the
      served frame cannot be drawn (`slots._serve_kept`), and the share's write pinned it for
      the component (`card_pins.pin_card_frames`)."""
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
    """The disposition of each of `pairs` at `now`, as `frame_disposition` judges it, with each
    distinct object read once and at most `object_checks` reads in flight. A failed read
    raises and cancels the reads not yet started."""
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
    """Every stored recipe row `normalise-recipes` may still bring to `RECIPE_FORM`, a row whose
    verdict is `replay_verdict.Settleable`, oldest first. These are the rows the analysis route
    answers `recipe_not_migrated` once `analysis_refuse_unmigrated_recipes` is on, and so are
    the rows a version 1 store wrote since the last sweep, whether or not a card draws them now:
    a derived root nested in another recipe is read only through that recipe. The recipe store
    writes one for a body its rewrite cannot bring to `RECIPE_FORM` (`recipe_store.RecipeStore.
    write_recipe`, logged as `datasets_recipe_stored_unnormalised`), so such a row is also one
    the sweep left, one `restore-recipes` put back, or one an apis release older than that store
    wrote. The rows are read `page_size` to a transaction, so the run has one page of
    bodies, never the table."""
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
    """The check a deploy that turns on strict recipe reads waits on: return 0 when
    `run_list_frame_references` with `accept` passes and every unswept recipe row
    (`unswept_recipes`) is one `accept` names as `recipe_unmigrated`, else 1.

    The listing writes its lines to `out` and its summary line to stderr. Each unswept row
    `accept` does not name gets one `datasets_reference_gate_unswept` line on stderr, then one
    `datasets_reference_gate` line counts the rows (`unswept`), those accepted
    (`unswept_accepted`) and those refused (`unswept_refused`), and states whether the listing
    passed (`references_passed`). An unswept row is a version 1 row that no sweep has reached,
    so a pass means none was written after the last sweep it saw."""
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
    """A `gs://bucket/object` URI, split."""

    bucket: str
    name: str


_GCS_SCHEME = "gs://"


FRAME_REFERENCES_MEDIA_TYPE = "application/x-ndjson"


def references_out(value: str) -> Path | GcsObject:
    """The `--out` of `list-frame-references`: a `gs://bucket/object` URI naming both parts,
    else a local path.

    Raises:
        ValueError: A `gs://` URI names no bucket or no object.
    """
    if not value.startswith(_GCS_SCHEME):
        return Path(value)
    return _gcs_object(value)


def _gcs_object(value: str) -> GcsObject:
    """The bucket and object a `gs://bucket/object` URI names.

    Raises:
        ValueError: `value` is no `gs://` URI, or names no bucket or no object.
    """
    bucket, _, name = value.removeprefix(_GCS_SCHEME).partition("/")
    if not value.startswith(_GCS_SCHEME) or not bucket or not name or name.endswith("/"):
        raise JobRefusal(f"{value!r} names no gs://bucket/object")
    return GcsObject(bucket=bucket, name=name)


def storage_client() -> Any:
    """The Cloud Storage client the task writes a `gs://` `--out` and reads the gate's
    exceptions object with, on the runtime identity's default credentials."""
    from google.cloud import storage

    return storage.Client()


def artifact_objects() -> ObjectHeld:
    """The `ObjectHeld` the task reads each drawable frame's object with, on the runtime
    identity's default credentials."""
    return gcs_object_held(storage_client())


def list_frame_references(accept: Sequence[str], out: str | None) -> int:
    """Run `run_list_frame_references` over both runtime databases into a scratch file, then
    copy the file to stdout, to a new local file `out` names, or to the new `gs://` object it
    names (`upload_references`). A local `out` naming an existing file fails before the run
    reads anything. Every target is written once the run has read every reference, so a failed
    read writes nothing, a failed copy deletes the local file it began, and the copy streams, so
    memory does not grow with the list. Any failure, a malformed `--accept` (`accepted_references`), an `out` naming
    no `gs://` object or an existing file, a missing setting, a store, object read or upload
    failure, or a defect, exits 2 with one `datasets_maintenance_failed` line on stderr with
    the exception class and traceback."""
    return _listed(
        task="list-frame-references",
        accepted=lambda: accepted_references(accept),
        out=out,
        run=run_list_frame_references,
    )


def reference_gate() -> int:
    """Run `run_reference_gate` over both databases the job's settings name, with the exceptions
    `_reference_gate_accepted` reads, the listing going to stdout once every reference is read.
    It does not take any argument, so an execution can run nothing else, and it writes to no store and no
    bucket. Any failure, a malformed exception or an object it cannot read among them, exits 2
    as `list-frame-references` does, before it judges anything."""
    return _listed(
        task="reference-gate",
        accepted=_reference_gate_accepted,
        out=None,
        run=run_reference_gate,
    )


def _reference_gate_accepted() -> dict[FramePair, FrameReferenceDisposition]:
    """The exceptions listed in `REFERENCE_GATE_ACCEPTS` together with those of the object
    `REFERENCE_GATE_ACCEPTS_URI` names (`reference_gate_accepts_object`). A pair both name
    must take one disposition in both. With the URI set it writes one
    `datasets_reference_gate_accepts` line counting the exceptions each source lists and
    naming the object's generation and SHA-256. Unset or
    blank, it reads no object and writes no line.

    Raises:
        ValueError: An entry is malformed, or names a pair another names, in its source or
            in another disposition in the other.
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
    """The body `list_frame_references` and `reference_gate` share: `run` over both
    databases, with the exceptions `accepted` reads, into a scratch file copied to `out` once
    the run returns."""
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
    """The `gs://` object `list-frame-references` writes already contains other bytes."""

    def __init__(self, target: GcsObject) -> None:
        super().__init__(
            f"gs://{target.bucket}/{target.name} already holds another list; name a new object"
        )


_UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024
"""The resumable upload's chunk, a multiple of 256 KiB, so an upload holds one chunk of the
list in memory, not the whole list."""


def upload_references(target: GcsObject, source: Path) -> None:
    """Create the object `target` with the bytes of the file `source`, streamed a chunk at a
    time, only when no object has its name (`if_generation_match=0`). When one does, the
    write stands only if that object's CRC32C is the file's: the client retries an upload whose
    first attempt may have landed, and the retry then finds the object the first attempt wrote.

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
    """Take the share `share_id` down as its owner's delete does, and log whether one was up."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.store.shares import ShareNotFound

    try:
        share_store.delete_share(share_id=share_id)
    except ShareNotFound:
        emit("presentation_share_take_down_not_found", share_id=share_id)
        return
    emit("presentation_share_taken_down", share_id=share_id)


def _take_down_mapped_share(presentation: DatasetStore, share_id: str) -> None:
    """Retire the public link after edit authority has moved to a page or slot."""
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
    # A retry must finish releasing holds even if the withdrawal already committed.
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
    """Erase the text of the shares taken down before the store's triggers did
    (`1012_erase_taken_down_text.sql`), by firing those triggers, or count them."""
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
