"""Read the rendering a stored dataset version was minted as from the files linked under it.

Two options mint a separate version (`dfo_apis.datasets.render.reshape.DerivedVersion`): a `groupby`
collapse and a party-totals cut (`without_party_totals`), alone or together. A version record
states only the raw version a derived version came from (`base_content_version`). The options
themselves are in the `rendering` of the requested-format file linked under the version, which
records `without_party_totals` only when true (`render.artifact_rendering`). The stored frame's
rendering (canonical frame or frame1) is the same for every frame and the statistics file's for
every version, so neither records them. A file linked as incomplete
(`render.incomplete_rendering`) has the same rows as its complete rendering, so it records
the options and counts as a requested-format file.

`rendering_of` resolves the rendering a version is (`StoredRendering`) from its record and the
files linked under it, and `StoredRendering.to_record` and `from_record` include it as the JSON
object a card revision stores. A version recorded under several renderings, which were one
frame when their files were linked under it, is all of them. The frame refresh answers it while
they make one frame from the head, and refreshes it as the plain rendering when that is one of
them, else as the first of its minting options by `ordered_mintings`. The frame refresh
(`dfo_apis.datasets.doors.minting.refresh`), the versions list (`dfo_apis.datasets.doors.stored.versions`) and the
description backfill (`dfo_apis.maintenance.cli`) resolve a version's options here.

`serving_frames` is the one rule for which stored frames serve a version and how a render reads
each, from the version record and the renderings linked under it, and `recorded_party_cut` the
cut a render of a derived version from its base frame replays.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import cast

from pydantic import ValidationError

from dfo_apis.datasets.frames.frame_name import is_statistics_rendering
from dfo_apis.datasets.frames.groupby import latest_window_spans_years, refuse_mixed_latest_sum
from dfo_apis.datasets.frames.party_totals import TRACE_KEY, PartyTotalsCut
from dfo_apis.datasets.models.options import GroupbyOptions, MintOptions
from dfo_apis.datasets.render.renditions import (
    is_canonical_frame_rendering,
    is_frame1_rendering,
)
from dfo_apis.datasets.render.reshape import FrameMode
from dfo_apis.datasets.wire.records.versions import HeadVersion, link_stamp
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts
from dfo_data_tools.platform.wire.problem import Refusal

_GROUPBY_KEY = "groupby"
_WITHOUT_PARTY_TOTALS_KEY = "without_party_totals"


@dataclass(frozen=True)
class MintingOptions:
    """The options of a rendering that mint a separate version: its `groupby`, and
    whether it leaves out party totals. A plain rendering has neither. Equal options hash
    alike, by `_minting_order`, though `GroupbyOptions` does not hash."""

    groupby: GroupbyOptions | None = None
    without_party_totals: bool = False

    def __hash__(self) -> int:
        return hash(_minting_order(self))


def _recorded(rendering: Mapping[str, object]) -> MintingOptions | None:
    """The minting options `rendering` records, or `None` when it records none, or a groupby
    this build's grammar refuses."""
    groupby = rendering.get(_GROUPBY_KEY)
    without_party_totals = rendering.get(_WITHOUT_PARTY_TOTALS_KEY) is True
    if groupby is None:
        return MintingOptions(without_party_totals=True) if without_party_totals else None
    if not isinstance(groupby, Mapping):
        return None
    try:
        recorded = GroupbyOptions.model_validate(groupby)
    except ValidationError:
        return None
    return MintingOptions(groupby=recorded, without_party_totals=without_party_totals)


def records_unreadable_groupby(rendering: Mapping[str, object]) -> bool:
    """Whether `rendering` records a groupby this build's grammar refuses, so its minting
    options cannot be read."""
    return rendering.get(_GROUPBY_KEY) is not None and _recorded(rendering) is None


def recorded_mintings(renderings: Iterable[Mapping[str, object]]) -> list[MintingOptions]:
    """The minting options each of `renderings` records, in their order. A rendering whose
    groupby this build's grammar refuses counts as recording none."""
    return [recorded for rendering in renderings if (recorded := _recorded(rendering))]


def _minting_order(minting: MintingOptions) -> tuple[str, bool]:
    """A key of `minting`'s options, the same for equal options: its groupby's canonical JSON,
    or `""`, and whether it leaves out party totals."""
    groupby = minting.groupby
    return (
        json.dumps(groupby.model_dump(mode="json"), sort_keys=True) if groupby is not None else "",
        minting.without_party_totals,
    )


def ordered_mintings(mintings: Iterable[MintingOptions]) -> tuple[MintingOptions, ...]:
    """Each different set of `mintings`, in an order of the options alone: a party-totals cut
    alone first, then each groupby by its canonical JSON, without the cut before with it. The
    order of the files that recorded them does not move it."""
    return tuple(sorted(_distinct(mintings), key=_minting_order))


def _distinct(mintings: Iterable[MintingOptions]) -> tuple[MintingOptions, ...]:
    """Each different set of `mintings`, in the order each first appears."""
    distinct: list[MintingOptions] = []
    for minting in mintings:
        if minting not in distinct:
            distinct.append(minting)
    return tuple(distinct)


def recorded_minting(renderings: Iterable[Mapping[str, object]]) -> MintingOptions | None:
    """The minting options the first of `renderings` to record some records, or `None`."""
    return next(iter(recorded_mintings(renderings)), None)


def head_mintings(version: HeadVersion, *, head_content_version: str) -> list[MintingOptions]:
    """The minting options the files linked under `version` record as made from
    `head_content_version`, by cases 2 and 3 of the frame refresh's rule
    (`dfo_apis.datasets.doors.minting.refresh`): each link naming that head, and every link while `version`'s record identifies that head as its base and
    every file of minting options linked under it records one minting. A file recording a
    groupby this build's grammar refuses records a minting case 3 cannot read, so it keeps
    case 3 from applying."""
    links = version.links
    every = recorded_mintings(link.rendering for link in links)
    if (
        version.base_content_version == head_content_version
        and len(ordered_mintings(every)) == 1
        and not any(records_unreadable_groupby(link.rendering) for link in links)
    ):
        return every
    return recorded_mintings(link.rendering for link in links if head_content_version in link.heads)


def mintings_rendered_under(
    version: HeadVersion, *, head_content_version: str, code_index_stamp: str
) -> list[MintingOptions]:
    """The minting options the files linked under `version` record as rendered from
    `head_content_version` under `code_index_stamp`, the code index and render format
    (`versions.rendering_stamp`): each link whose row for that head records that stamp
    (`HeadLink.rendered_under`), with the sum rule for a summing rendering
    (`versions.link_stamp`). A link written before rows recorded a stamp, under another index,
    under an earlier render format (`versions.RENDER_FORMAT`) or, for a sum, under an earlier
    sum rule (`versions.SUM_RULE`) records none, so a render from that head under this index may
    make another version."""
    return recorded_mintings(
        link.rendering
        for link in version.links
        if link.rendered_under.get(head_content_version)
        == link_stamp(code_index_stamp, link.rendering)
    )


def refuse_summed_version(
    version: StoredVersion | None,
    applied_window: Mapping[str, object] | None,
    renderings: Iterable[Mapping[str, object]],
) -> None:
    """Refuse a read of `version`, a derived version that may have a groupby's summed rows,
    when its stored applied window `applied_window`, its base's, is `latest` and spans several
    years (`groupby.refuse_mixed_latest_sum`), as a render of that groupby refuses
    (`groupby.refuse_stored_mixed_latest_sum`).

    A version recording `frame_summed` false is a party-totals cut and passes. One recording
    no groupby file among the files linked under it, `renderings`, has no sum and passes.
    Otherwise a version recording `frame_summed` true has a sum and refuses. One recorded
    before versions stated it (`frame_summed` null) is told apart by its files: linking its
    cut's file, a cut with no groupby, names it the cut, which passes. Otherwise its
    groupby files cannot say whether its frame is a sum or a cut whose files a later groupby
    rendered, and it refuses.

    Raises:
        RollupNotSummableError: `version` may sum the statistical variables of such a frame.
    """
    if (
        version is None
        or version.base_content_version is None
        or version.frame_summed is False
        or not latest_window_spans_years(applied_window)
    ):
        return
    mintings = recorded_mintings(renderings)
    if not any(minting.groupby is not None for minting in mintings):
        return
    if version.frame_summed is None and any(
        minting.groupby is None and minting.without_party_totals for minting in mintings
    ):
        return
    refuse_mixed_latest_sum(applied_window)


def records_plain_file(renderings: Iterable[Mapping[str, object]]) -> bool:
    """Whether one of `renderings` is a requested-format file with no minting options: any file
    other than the stored frame and statistics files that does not record a groupby and does not omit
    party totals."""
    return any(
        _GROUPBY_KEY not in rendering
        and rendering.get(_WITHOUT_PARTY_TOTALS_KEY) is not True
        and not is_canonical_frame_rendering(rendering)
        and not is_frame1_rendering(rendering)
        and not is_statistics_rendering(rendering)
        for rendering in renderings
    )


def derived_version_sums(
    trace: Mapping[str, object], renderings: Iterable[Mapping[str, object]]
) -> bool:
    """Whether a derived version with `trace`, linking files of `renderings`, is a collapse
    that sums its definition's variables. A version whose trace names no party totals left out
    is a collapse. One that names some is a cut, and a collapse of it when a file linked under
    it records a groupby. A groupby that left the cut frame unchanged is recorded the same way
    and reads as a collapse here."""
    if TRACE_KEY not in trace:
        return True
    return any(minting.groupby is not None for minting in recorded_mintings(renderings))


@dataclass(frozen=True)
class ServingFrame:
    """A stored frame that can serve a version: the frame stored under `content_version`,
    which a render reads as `mode` says."""

    content_version: str
    mode: FrameMode


def serving_frames(
    version: StoredVersion, *, renderings: Iterable[Mapping[str, object]]
) -> tuple[ServingFrame, ...]:
    """The stored frames that can serve `version`, in the order a reader tries them, of the
    version record and the `renderings` of the files linked under it alone.

    A raw version is served by its frame (`FrameMode.RAW`). A derived version is served by
    its frame when the record indicates what that frame has (`own_frame_mode`), then by its
    base version's frame (`FrameMode.RAW`), from which every derived version renders anew."""
    base = version.base_content_version
    if base is None:
        return (ServingFrame(content_version=version.content_version, mode=FrameMode.RAW),)
    base_frame = ServingFrame(content_version=base, mode=FrameMode.RAW)
    own_mode = own_frame_mode(version, renderings=renderings)
    if own_mode is None:
        return (base_frame,)
    return (ServingFrame(content_version=version.content_version, mode=own_mode), base_frame)


def own_frame_mode(
    version: StoredVersion, *, renderings: Iterable[Mapping[str, object]]
) -> FrameMode | None:
    """What derived `version`'s frame has, or `None` when the record cannot say.

    `StoredVersion.frame_summed` says it when recorded. Without it, a version whose trace names
    no party totals left out is a collapse alone, so its frame is the collapse. A party-totals
    cut linking a file minted with no groupby is the cut frame, since that file's render minted
    the cut frame as this version. A cut whose files all record a groupby, or record no minting
    options, has the collapse when the groupby summed and the cut frame when it did not, and
    the record does not say which."""
    if version.frame_summed is not None:
        return FrameMode.SUMMED if version.frame_summed else FrameMode.CUT
    # Only a dataset version identifies a base.
    assert isinstance(version.facts, ManifestFacts)
    if TRACE_KEY not in version.facts.trace:
        return FrameMode.SUMMED
    if any(minting.groupby is None for minting in recorded_mintings(renderings)):
        return FrameMode.CUT
    return None


def recorded_party_cut(version: StoredVersion) -> PartyTotalsCut:
    """The party-totals cut derived `version`'s trace records (`TRACE_KEY`), which a render of
    it from its base version's frame replays (`PartyTotalsCut.of_trace_entries`), so the cut
    frame hashes to the version it minted whatever the code index and the cut's rule now
    decide. A trace naming no totals records a cut that left nothing out."""
    # Only a dataset version identifies a base.
    assert isinstance(version.facts, ManifestFacts)
    return PartyTotalsCut.of_trace_entries(
        cast("list[Mapping[str, object]]", version.facts.trace.get(TRACE_KEY, []))
    )


class RenderingNotRecorded(Refusal):
    """The frame is not established as one rendering of the current data. Maps to
    `rendering_not_recorded` (422). Its detail names the case:

    - with neither keyword, a derived frame with no linked file recording its minting options;
    - with `renderings` and `unmade`, a rendering the raw version a rebuild materialised cannot
      make.
    - with `renderings` and `unmade_at_head`, a raw version recorded under that many renderings,
      the plain one among them, whose servable head cannot make one of them, with no rebuild;
    - with `renderings` and `agreed_on`, renderings that make one frame from the current data,
      `agreed_on`, which is not the version the rebuild served;
    - with `renderings` and `plain` alone, a raw version recorded under that many renderings,
      the plain one among them, that are not part of one frame of the current data;
    - with `renderings` alone, a version recorded under that many renderings, which were one
      frame when recorded and make different frames from the current data.
    - with `unreadable_record`, a card revision's recorded rendering that names no rendering
      this build reads.
    """

    code = "rendering_not_recorded"

    def __init__(
        self,
        *,
        spec_id: str,
        content_version: str,
        renderings: int = 1,
        agreed_on: str | None = None,
        unmade: bool = False,
        unmade_at_head: bool = False,
        plain: bool = False,
        unreadable_record: bool = False,
    ) -> None:
        named = f"{spec_id!r} at content_version {content_version!r}"
        if unreadable_record:
            detail = f"the card's recorded rendering of {named} names no rendering this build reads"
        elif unmade:
            detail = (
                f"{named} was recorded under {renderings} renderings, and one of them cannot be "
                "made from the dataset as rebuilt"
            )
        elif unmade_at_head:
            detail = (
                f"{named} was recorded under {renderings} renderings, the plain one among them, "
                "and the dataset's current head cannot make one of them"
            )
        elif agreed_on is not None:
            detail = (
                f"{named} was recorded under {renderings} renderings; they make "
                f"{agreed_on!r} from the current data, which is not the version the rebuild "
                "served"
            )
        elif renderings > 1 and plain:
            detail = (
                f"the rendering of {named} is ambiguous: the version links a groupby sum or "
                "party-totals cut and a plain file, and the renderings of the current data are "
                "no longer one frame"
            )
        elif renderings > 1:
            detail = (
                f"{named} was recorded under {renderings} renderings, which were one frame "
                "then; the current data renders them as different frames, so the frame is no "
                "longer one rendering"
            )
        else:
            detail = (
                f"{named} is a derived version, and no file linked under it records the "
                "groupby or party-totals cut it was minted with"
            )
        super().__init__(detail)


def frame_options(minting: MintingOptions | None) -> MintOptions:
    """The options a mint of a frame takes: the bare frame-layout parquet `ai` mints a frame
    with, plus the minting options."""
    if minting is None:
        return MintOptions(format="parquet", bundle=False, layout="frame")
    return MintOptions(
        format="parquet",
        bundle=False,
        groupby=minting.groupby,
        without_party_totals=minting.without_party_totals,
        layout="frame",
    )


@dataclass(frozen=True)
class StoredRendering:
    """The rendering of its dataset a stored frame is, read from its version record and the
    files linked under it.

    A version is recorded under each rendering a file linked under it records (`renderings`):
    the plain rendering (a raw version's frame, recorded by a plain requested-format file or
    by no file of minting options) when `plain`, and each of `mintings`. Those renderings were
    one frame when their files were linked, since a version is the content its rows hash to. A
    rendering with no `mintings` is the plain one, so each rendering has one value.

    Raises:
        ValueError: `plain` with no `mintings`, which is the plain rendering already.
    """

    # The raw version the frame is, or was derived from.
    base_content_version: str
    # The frame's version is a separate derived version, not a raw version.
    collapsed: bool = False
    # Each different set of minting options a file linked under the frame's version records,
    # in the order the files were linked.
    mintings: tuple[MintingOptions, ...] = ()
    # The plain rendering is recorded beside `mintings`.
    plain: bool = False

    def __post_init__(self) -> None:
        if self.plain and not self.mintings:
            raise ValueError("a rendering with no minting options is the plain one already")

    @cached_property
    def renderings(self) -> tuple[MintingOptions | None, ...]:
        """Every rendering the frame's version is recorded under, `None` for the plain one,
        which comes first when recorded, then `mintings` in `ordered_mintings` order. The first
        is the one the frame refreshes and rebuilds as."""
        plain: tuple[MintingOptions | None, ...] = (
            (None,) if self.plain or not self.mintings else ()
        )
        return plain + ordered_mintings(self.mintings)

    @property
    def ambiguous(self) -> bool:
        """Whether the frame's version is recorded under two or more renderings."""
        return len(self.renderings) > 1

    @property
    def refreshes_as(self) -> MintingOptions | None:
        """The rendering the frame refreshes and rebuilds as, the first of `renderings`."""
        return self.renderings[0]

    @property
    def options(self) -> MintOptions:
        """The options a mint of the rendering the frame refreshes as takes (`frame_options`)."""
        return frame_options(self.refreshes_as)

    def to_record(self) -> dict[str, object]:
        """This rendering as the JSON object a card revision stores
        (`presentation.component_revision.frame_rendering`), read back by `from_record`."""
        return {
            "base_content_version": self.base_content_version,
            "minting": _minting_record(next(iter(ordered_mintings(self.mintings)), None)),
            # A reader of records without `plain` reads `ambiguous` as the plain rendering
            # being one of several, and refreshes any other record as `minting`, the minting
            # this build refreshes it as when the plain rendering is not one of them.
            "ambiguous": self.plain,
            "collapsed": self.collapsed,
            "mintings": [_minting_record(minting) for minting in self.mintings],
            "plain": None in self.renderings,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> StoredRendering:
        """The rendering `to_record` wrote. A record with no `plain` key was written when only
        a raw version linking a plain file was recorded under several renderings, so its
        `ambiguous`, or a `minting` of `None`, says the plain rendering is one of them.

        Raises:
            ValueError: `record` is not an object `to_record` writes, has a groupby this
                build's grammar refuses, or records no rendering: no minting options and no
                plain rendering.
        """
        try:
            recorded = cast("Sequence[Mapping[str, object]]", record["mintings"])
            minting = _minting_of(cast("Mapping[str, object] | None", record["minting"]))
            ambiguous = cast(bool, record["ambiguous"])
            mintings = _distinct(cast(MintingOptions, _minting_of(entry)) for entry in recorded)
            plain = cast(bool, record.get("plain", ambiguous or minting is None))
            if not mintings and not plain:
                raise ValueError("the record names no rendering")
            return cls(
                base_content_version=cast(str, record["base_content_version"]),
                collapsed=cast(bool, record["collapsed"]),
                mintings=mintings,
                plain=plain and bool(mintings),
            )
        except (KeyError, TypeError, ValidationError) as exc:
            raise ValueError(f"not a stored rendering record: {exc}") from exc


def _minting_record(minting: MintingOptions | None) -> dict[str, object] | None:
    if minting is None:
        return None
    return {
        "groupby": (
            minting.groupby.model_dump(mode="json") if minting.groupby is not None else None
        ),
        "without_party_totals": minting.without_party_totals,
    }


def _minting_of(record: Mapping[str, object] | None) -> MintingOptions | None:
    if record is None:
        return None
    groupby = record["groupby"]
    return MintingOptions(
        groupby=GroupbyOptions.model_validate(groupby) if groupby is not None else None,
        without_party_totals=cast(bool, record["without_party_totals"]),
    )


def rendering_of(
    *, spec_id: str, version: StoredVersion, renderings: Iterable[Mapping[str, object]]
) -> StoredRendering:
    """The rendering of `version`, stored under `spec_id` and linking files of `renderings`.

    A derived version is recorded under each set of minting options its files record. A raw
    version under those and the plain rendering, which a plain requested-format file records
    and which a raw version linking no file of minting options is. The frame refreshes as the
    plain rendering when that is recorded, else as the first minting options by
    `ordered_mintings`; `StoredRendering.mintings` keeps the order the files were linked in.

    Raises:
        RenderingNotRecorded: The version is derived and no file linked under it records
            minting options.
    """
    content_version = version.content_version
    renderings = list(renderings)
    mintings = _distinct(recorded_mintings(renderings))
    if version.base_content_version is not None:
        if not mintings:
            raise RenderingNotRecorded(spec_id=spec_id, content_version=content_version)
        return StoredRendering(
            base_content_version=version.base_content_version, collapsed=True, mintings=mintings
        )
    return StoredRendering(
        base_content_version=content_version,
        mintings=mintings,
        plain=bool(mintings) and records_plain_file(renderings),
    )


__all__ = [
    "MintingOptions",
    "RenderingNotRecorded",
    "ServingFrame",
    "StoredRendering",
    "derived_version_sums",
    "frame_options",
    "ordered_mintings",
    "own_frame_mode",
    "recorded_minting",
    "recorded_mintings",
    "recorded_party_cut",
    "records_plain_file",
    "records_unreadable_groupby",
    "rendering_of",
    "serving_frames",
]
