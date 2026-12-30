"""The version a mapped card was made on, which v1's rules for drawing it on another one read.

A v1 card that listed every country of its version draws every country of a later version that
lacks one of them, and a card that listed some draws the listed ones that are left
(`dfo_data_tools.assembler.intents.rolling.StoredSelect`). Only the version the card was made on
tells the two apart. A drawing on a version the card has yet to move to is refused when the original
cannot be read. A read of the version the card already stands on draws the listed countries that
are left, as v1 does. The rules apply while the editing state names the v1 card. An edit of the
selection or the source ends them, the rule for a table's columns included: the edited table draws
as a native `/v2` one, with a column for the variable its selection leaves unnamed when the version
holds one variable (`dfo_apis.presentation.components.chart._patch`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from itertools import zip_longest
from typing import TYPE_CHECKING, BinaryIO, cast

from dfo_apis.presentation.components.selection import SelectionRejected
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.pinned_map import equivalent_frame_versions
from dfo_data_tools.assembler.core.frame_view import dimension_columns, hashable_cell
from dfo_data_tools.assembler.core.ports import FrameRef, ResolvedFrame
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

if TYPE_CHECKING:
    from dfo_apis.stores.artifacts.store import Tier
    from dfo_apis.stores.database.store import DatasetStore
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex


ORIGINAL_VALUES = "legacy_original_values"
"""The editing-state member of a live card that was made on a v1 calculation: the distinct values and
the labels of that frame (`original_values`). The frame has no version to read them from."""


def original_values(frame: ResolvedFrame) -> dict[str, object]:
    """What `StoredSelect` reads of the frame a card was made on: each dimension's distinct values,
    in row order, in place of the rows, and the labels of those values."""
    columns = cast("Sequence[str]", frame.frame["columns"])
    rows = cast("Sequence[Sequence[object]]", frame.frame["rows"])
    dimensions = dimension_columns(columns=columns)
    held = [
        dict.fromkeys(hashable_cell(row[at]) for row in rows if row[at] is not None)
        for at in map(columns.index, dimensions)
    ]
    return {
        "columns": list(dimensions),
        "rows": [list(row) for row in zip_longest(*held)],
        "labels": {
            value: frame.labels[value]
            for values in held
            for value in values
            if isinstance(value, str) and value in frame.labels
        },
    }


def with_values(frame: ResolvedFrame, values: Mapping[str, object]) -> ResolvedFrame:
    """`frame` with `original_values` in place of its rows and labels."""
    return replace(
        frame,
        frame={"columns": values["columns"], "rows": values["rows"]},
        labels=cast("Mapping[str, str]", values["labels"]),
    )


class OriginalUnread(SelectionRejected):
    """The drawing's version lacks a listed value, and the version the card was made on cannot be
    read. The card does not move to the version, as an edited one would not."""

    def __init__(self, frame: FrameRef, why: str) -> None:
        self.version_id = frame.content_version
        self.why = why
        super().__init__(
            "value_unmatched",
            f"The version lacks a value the card lists, and version {frame.content_version} of "
            f"{frame.spec_id}, which the card was made on, {why}.",
            pointer="/select/intent",
        )


class OriginalBusy(RuntimeError):
    """The file store did not answer for the version the card was made on, so the drawing can be
    tried again."""

    def __init__(self, frame: FrameRef) -> None:
        super().__init__(
            f"the file of version {frame.content_version} of {frame.spec_id} did not answer"
        )


@dataclass(frozen=True, slots=True)
class SavedOn:
    """The frame a mapped card was made on, as v1 recorded it, and the stores that read it.
    `open_file` opens a file by its bucket tier, object name and recorded size.
    `settled` says that the card already stands on the version drawn, so the move there was judged
    and an original that cannot be read no longer refuses the drawing. `values` are the
    `original_values` of a calculation, read in place of a version."""

    frame: FrameRef
    datasets: DatasetStore
    open_file: Callable[[Tier, str, int], AbstractContextManager[BinaryIO]]
    code_index: Callable[[], CodeIndex | None]
    settled: bool = False
    values: Mapping[str, object] | None = None

    def version(self) -> v2_versions.Version:
        """The `/v2` version of the frame.

        Raises:
            OriginalUnread: It has no version, or the version was withdrawn or has expired.
        """
        from dfo_apis.presentation.reads.withdrawn import draws_withdrawn

        pair = (self.frame.spec_id, self.frame.content_version)
        with self.datasets.transaction(deadline=bounded_deadline(None)) as tx:
            found = equivalent_frame_versions(tx, [pair]).get(pair)
            version = v2_versions.get_version(tx, found[1]) if found is not None else None
            if version is None:
                raise OriginalUnread(self.frame, "is not recorded")
            if draws_withdrawn(tx, self.frame):
                raise OriginalUnread(self.frame, "was withdrawn")
            if version.expires_at is not None and version.expires_at <= v2_versions.database_now(
                tx
            ):
                raise OriginalUnread(self.frame, "has expired")
        return version

    def file_bytes(self, version: v2_versions.Version) -> bytes:
        """The bytes of the version's Parquet, one more than it records when the file is longer.

        Raises:
            OriginalUnread: The version has no file, or the file is gone.
            OriginalBusy: The file store did not answer.
        """
        from dfo_apis.datasets.serving.builds.keeping import file_location

        if (file := version.files.get("parquet")) is None:
            raise OriginalUnread(self.frame, "has no stored rows")
        tier, name = file_location(version, "parquet")
        try:
            with self.open_file(tier, name, file.bytes) as stream:
                return stream.read(file.bytes + 1)
        except ObjectMissing:
            raise OriginalUnread(self.frame, "has lost its file") from None
        except MemoryError:
            raise
        except Exception as exc:
            raise OriginalBusy(self.frame) from exc

    def codes_by_label(self, frame: ResolvedFrame) -> Mapping[str, Mapping[str, str]]:
        """The codes of `frame` by label, by which v1 reads a card that lists codes by label."""
        from dfo_apis.presentation.frames.refs import codes_by_label

        index = self.code_index()
        if index is None:
            return {}
        return codes_by_label(
            columns=cast("Sequence[str]", frame.frame["columns"]),
            rows=cast("Sequence[Sequence[object]]", frame.frame["rows"]),
            index=lambda: index,
        )


def saved_on(
    state: Mapping[str, object],
    *,
    datasets: DatasetStore,
    open_file: Callable[[Tier, str, int], AbstractContextManager[BinaryIO]],
    code_index: Callable[[], CodeIndex | None],
    settled: bool = False,
) -> SavedOn | None:
    """What v1's rules read for the card of an editing state, or `None` for a state that names no
    v1 card. A live share's slot can name a later frame in `legacy_frame_*`, so the frame comes
    from the card's own v1 payload."""
    if "legacy_component_id" not in state:
        return None
    payload = cast("Mapping[str, object]", state.get("legacy_payload") or {})
    provenance = cast("Mapping[str, object]", payload.get("provenance") or {})
    inputs = cast("Sequence[Mapping[str, str]]", provenance.get("inputs") or ())
    if not inputs:
        return None
    frame = FrameRef(spec_id=inputs[0]["spec_id"], content_version=inputs[0]["content_version"])
    values = cast("Mapping[str, object] | None", state.get(ORIGINAL_VALUES))
    return SavedOn(frame, datasets, open_file, code_index, settled, values)
