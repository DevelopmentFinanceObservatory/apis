"""Reads which rendering a stored version was minted as, from the files linked under it.

A `groupby` collapse and a party-totals cut mint a separate version, whose record states only its
base. The options are in the `rendering` of its requested-format files, never of the stored frame or
statistics files. `serving_frames` is the one rule for which stored frames serve a version.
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
from dfo_apis.datasets.frames.party_totals import TRACE_KEY
from dfo_apis.datasets.models.options import GroupbyOptions, MintOptions
from dfo_apis.datasets.render.renditions import (
    is_canonical_frame_rendering,
    is_frame1_rendering,
)
from dfo_apis.datasets.render.reshape import FrameMode
from dfo_apis.datasets.wire.records.versions import HeadVersion, link_stamp
from dfo_apis.stores.database.version_facts import ManifestFacts
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_data_tools.platform.wire.problem import Refusal

_GROUPBY_KEY = "groupby"
_WITHOUT_PARTY_TOTALS_KEY = "without_party_totals"


@dataclass(frozen=True)
class MintingOptions:
    """Equal options hash alike, though `GroupbyOptions` does not hash."""

    groupby: GroupbyOptions | None = None
    without_party_totals: bool = False

    def __hash__(self) -> int:
        return hash(_minting_order(self))


def _recorded(rendering: Mapping[str, object]) -> MintingOptions | None:
    """`None` when the rendering records no options or a groupby this build's grammar refuses."""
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


def recorded_mintings(renderings: Iterable[Mapping[str, object]]) -> list[MintingOptions]:
    return [recorded for rendering in renderings if (recorded := _recorded(rendering))]


def _minting_order(minting: MintingOptions) -> tuple[str, bool]:
    groupby = minting.groupby
    return (
        json.dumps(groupby.model_dump(mode="json"), sort_keys=True) if groupby is not None else "",
        minting.without_party_totals,
    )


def ordered_mintings(mintings: Iterable[MintingOptions]) -> tuple[MintingOptions, ...]:
    """The order depends on the options alone, not on the files that recorded them."""
    return tuple(sorted(_distinct(mintings), key=_minting_order))


def _distinct(mintings: Iterable[MintingOptions]) -> tuple[MintingOptions, ...]:
    distinct: list[MintingOptions] = []
    for minting in mintings:
        if minting not in distinct:
            distinct.append(minting)
    return tuple(distinct)


def mintings_rendered_under(
    version: HeadVersion, *, head_content_version: str, code_index_stamp: str
) -> list[MintingOptions]:
    """The minting options whose links record that they rendered from this head under this stamp and
    sum rule. Others may make another version.
    """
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
    """Refuse a derived version that may hold sums of a `latest` frame spanning several years, as a
    render would. A version recorded before `frame_summed` with only groupby files cannot be told
    from a cut, and is refused.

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
    return any(
        _GROUPBY_KEY not in rendering
        and rendering.get(_WITHOUT_PARTY_TOTALS_KEY) is not True
        and not is_canonical_frame_rendering(rendering)
        and not is_frame1_rendering(rendering)
        and not is_statistics_rendering(rendering)
        for rendering in renderings
    )


@dataclass(frozen=True)
class ServingFrame:
    content_version: str
    mode: FrameMode


def serving_frames(
    version: StoredVersion, *, renderings: Iterable[Mapping[str, object]]
) -> tuple[ServingFrame, ...]:
    """In the order a reader tries them: a derived version's own frame when the record says what it
    has, then its base's raw frame, from which any derived version renders anew.
    """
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
    """What a derived version's frame has, or `None`. Without `frame_summed`, a cut whose files all
    record a groupby or no options may hold the collapse or the cut frame.
    """
    if version.frame_summed is not None:
        return FrameMode.SUMMED if version.frame_summed else FrameMode.CUT
    assert isinstance(version.facts, ManifestFacts)
    if TRACE_KEY not in version.facts.trace:
        return FrameMode.SUMMED
    if any(minting.groupby is None for minting in recorded_mintings(renderings)):
        return FrameMode.CUT
    return None


class RenderingNotRecorded(Refusal):
    """A derived frame has no linked file recording its minting options. Maps to
    `rendering_not_recorded` (422)."""

    code = "rendering_not_recorded"

    def __init__(self, *, spec_id: str, content_version: str) -> None:
        super().__init__(
            f"{spec_id!r} at content_version {content_version!r} is a derived version, and no "
            "file linked under it records the groupby or party-totals cut it was minted with"
        )


def frame_options(minting: MintingOptions | None) -> MintOptions:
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
    """The rendering of its dataset a stored frame is. A version is recorded under several
    renderings when they were one frame, since a version is its rows' hash.

    Raises:
        ValueError: `plain` with no `mintings`.
    """

    base_content_version: str
    collapsed: bool = False
    # In the order the files were linked.
    mintings: tuple[MintingOptions, ...] = ()
    plain: bool = False

    def __post_init__(self) -> None:
        if self.plain and not self.mintings:
            raise ValueError("a rendering with no minting options is the plain one already")

    @cached_property
    def renderings(self) -> tuple[MintingOptions | None, ...]:
        """`None` is the plain rendering, which comes first. The first entry is what the frame
        refreshes as.
        """
        plain: tuple[MintingOptions | None, ...] = (
            (None,) if self.plain or not self.mintings else ()
        )
        return plain + ordered_mintings(self.mintings)

    @property
    def ambiguous(self) -> bool:
        return len(self.renderings) > 1

    @property
    def refreshes_as(self) -> MintingOptions | None:
        return self.renderings[0]

    @property
    def options(self) -> MintOptions:
        return frame_options(self.refreshes_as)

    def to_record(self) -> dict[str, object]:
        """The JSON a card revision stores (`presentation.component_revision.frame_rendering`)."""
        return {
            "base_content_version": self.base_content_version,
            "minting": _minting_record(next(iter(ordered_mintings(self.mintings)), None)),
            # A reader of records without `plain` takes `ambiguous` to mean the plain rendering is
            # one of several.
            "ambiguous": self.plain,
            "collapsed": self.collapsed,
            "mintings": [_minting_record(minting) for minting in self.mintings],
            "plain": None in self.renderings,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> StoredRendering:
        """Read what `to_record` wrote, including records with no `plain` key, where `ambiguous` or
        a `None` `minting` says the plain rendering is one of several.

        Raises:
            ValueError: Not such an object, an unsupported groupby, or no rendering.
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
    """Raises:
    RenderingNotRecorded: A derived version links no file with minting options.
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
    "frame_options",
    "ordered_mintings",
    "own_frame_mode",
    "recorded_mintings",
    "records_plain_file",
    "rendering_of",
    "serving_frames",
]
