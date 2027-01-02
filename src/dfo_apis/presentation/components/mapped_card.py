"""The `/v2` selection of a mapped v1 card, and the check that it draws what v1 draws."""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, cast

from dfo_frame_grammar import STAT_VAR_COLUMN, UNIT_COLUMN, unit_cell_from_json
from pyarrow import ArrowInvalid

from dfo_analysis_engine.definition.lines import STAT_VAR_PREFIX
from dfo_apis.datasets.analysis.builds.variable_names import plain_labels, variable_labels
from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.versions.manifests.description_facts import WARNING_DESTINATIONS
from dfo_apis.presentation.components.row_projection import served_rows, stored_rows
from dfo_apis.presentation.components.saved_on import OriginalBusy, SavedOn
from dfo_apis.presentation.components.selection import SelectionRejected, encoded
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.database.v2_versions import Version
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX
from dfo_data_tools.assembler.core.errors import AssemblerRefusal, ReleaseMismatch
from dfo_data_tools.assembler.core.frame_view import compute_structural_view, hashable_cell
from dfo_data_tools.assembler.core.ports import (
    TRANSIENT_FRAME_REASONS,
    FrameRef,
    FrameStore,
    FrameUnavailable,
    ResolvedFrame,
    RevisionRecord,
)
from dfo_data_tools.platform.telemetry.job_output import key_digest

if TYPE_CHECKING:
    from dfo_apis.presentation.reads.live import LiveFrames
    from dfo_apis.stores.database.store import DatasetStore
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup, NamesByServer
    from dfo_data_tools.platform.wire.caller import Caller

CARD_KINDS: Mapping[str, str] = {
    "line_chart": "line",
    "bar_chart": "bar",
    "stat_card": "key_number",
    "table": "table",
    "note_narration": "note",
    "source_card": "source",
}
_CHART_FIELDS = frozenset({"select", "window", "scale", "range", "order"})
INTENT_FIELDS: Mapping[str, frozenset[str]] = {
    "line": _CHART_FIELDS,
    "bar": _CHART_FIELDS,
    "table": frozenset({"select", "window", "order"}),
    "key_number": frozenset({"select", "window", "change"}),
}
_ELSEWHERE = frozenset({"type", "frame_ref", "title"})
type DeferralCode = Literal[
    "record_missing",
    "kind_unsupported",
    "too_many_items",
    "slot_not_shown",
    "frame_unmapped",
    "calculation_unbuilt",
    "frame_gone",
    "intent_unsupported",
    "drawing_refused",
    "values_differ",
    "periods_differ",
    "labels_differ",
    "units_differ",
    "order_differs",
    "settings_differ",
    "saved_drawing_unavailable",
    "labels_unread",
    "frame_unread",
    "version_unavailable",
    "version_withdrawn",
    "keep_unfinished",
    "changed_during_map",
    "failed",
]
type StatedDifference = Literal["sources_differ", "warnings_differ", "codes_unnamed"]
"""Defers no card, since `/v2` can state a source or warning that v1 left out."""


class MappingDeferred(Exception):
    def __init__(self, code: DeferralCode, detail: str) -> None:
        self.code: DeferralCode = code
        super().__init__(detail)


def draws_saved_card(state: Mapping[str, object]) -> bool:
    """A mapped card with an intent is drawn as a `/v2` chart, on a read and a live refresh alike."""
    select = cast("Mapping[str, object]", state.get("select") or {})
    return "legacy_component_id" in state and "intent" not in select


def mapped_intent(kind: str, stored: Mapping[str, object]) -> dict[str, object]:
    """Raises:
    MappingDeferred: `stored` has a field that no `/v2` member takes.
    """
    intent = {name: value for name, value in stored.items() if name not in _ELSEWHERE}
    if unknown := sorted(intent.keys() - INTENT_FIELDS[kind]):
        raise MappingDeferred(
            "intent_unsupported", f"the {kind} intent has fields with no v2 member: {unknown}"
        )
    return intent


_INTERNAL = frozenset({"id", "series_id", "source_ref"})
"""Keys that no reader sees."""

_CODE_BY_KEY: Mapping[str, DeferralCode] = {
    "value": "values_differ",
    "change": "values_differ",
    "series": "values_differ",
    "points": "values_differ",
    "rows": "values_differ",
    "period": "periods_differ",
    "label": "labels_differ",
    "title": "labels_differ",
    "dimensions": "labels_differ",
    "unit": "units_differ",
}
"""A nested key without a code takes its parent's; any other key is a setting."""


_NAMED_CODES = frozenset({"labels_differ", "units_differ"})


def drawing_difference(
    saved: Mapping[str, object],
    drawn: Mapping[str, object],
    *,
    name_of: Callable[[str], str | None],
    titled: bool = True,
) -> tuple[DeferralCode, str] | None:
    """The first difference a reader could see between v1's drawing and the `/v2` one.

    Allowed: internal identifiers, settings only `/v2` records, a bare graph id that `/v2` names,
    the case of a label's first letter, a title the drawing made up, and a key number's saved title
    that states the drawn one twice, cut to `LABEL_MAX`.
    """

    def compare(
        old: object, new: object, code: DeferralCode, place: str
    ) -> tuple[DeferralCode, str] | None:
        if old == new or (not titled and place == "/title/text" and old and new):
            return None
        if (
            place == "/title/text"
            and saved.get("type") == "stat_card"
            and old == f"{new} — {new}"[:LABEL_MAX]
        ):
            return None
        if isinstance(old, dict) and isinstance(new, dict):
            for key in sorted((old.keys() | new.keys()) - _INTERNAL):
                if key not in old and key not in _CODE_BY_KEY and code == "settings_differ":
                    continue
                found = compare(
                    old.get(key), new.get(key), _CODE_BY_KEY.get(key, code), f"{place}/{key}"
                )
                if found is not None:
                    return found
            return None
        if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
            differences = (
                compare(a, b, code, f"{place}/{index}")
                for index, (a, b) in enumerate(zip(old, new, strict=True))
            )
            found = next((item for item in differences if item is not None), None)
            if found is not None and sorted(map(_visible, old)) == sorted(map(_visible, new)):
                return "order_differs", place
            return found
        if (
            code in _NAMED_CODES
            and isinstance(old, str)
            and isinstance(new, str)
            and (
                name_of(old.removeprefix("dcid:")) == new
                or (code == "labels_differ" and _capitalised(old) == _capitalised(new))
            )
        ):
            return None
        return code, place

    return compare(_plain(saved), _plain(drawn), "settings_differ", "")


def _capitalised(name: str) -> str:
    return name[:1].upper() + name[1:]


def stated_differences(
    saved: Mapping[str, object], drawn: Mapping[str, object]
) -> frozenset[StatedDifference]:
    """Sources compare by graph id, else name; warnings by kind and text, or by kind when v1 stated
    them as description caveats.
    """
    old, new = _sources(saved), _sources(drawn)
    by = "ref" if all("ref" in source for source in (*old, *new)) else "name"
    found: set[StatedDifference] = set()
    if {source.get(by) for source in old} != {source.get(by) for source in new}:
        found.add("sources_differ")
    stated = cast("list[Mapping[str, object]]", _provenance(drawn).get("warnings") or [])
    description = cast("Mapping[str, object] | None", saved.get("description"))
    if description is None:
        kept = cast("list[Mapping[str, object]]", _provenance(saved).get("warnings") or [])
        differ = {(one["kind"], one["detail"]) for one in kept} != {
            (one["kind"], one["detail"]) for one in stated
        }
    else:
        caveats = cast("list[Mapping[str, object]]", description.get("caveats") or [])
        kinds = {_WARNING_OF_CAVEAT.get(cast(str, one["kind"])) for one in caveats} - {None}
        differ = kinds != {
            one["kind"] for one in stated if one.get("code") in {None, *_CODES_WITH_CAVEAT}
        }
    if differ:
        found.add("warnings_differ")
    return frozenset(found)


_WARNING_OF_CAVEAT = {
    "coverage_gap": "coverage_gap",
    "reporters_summed": "comparability_break",
    "reporters_combined": "comparability_break",
    "change_left_out": "change_left_out",
}
"""`estimated` has no warning, since a manifest states a projected deflator in its description."""

_CODES_WITH_CAVEAT = {
    code for code, route in WARNING_DESTINATIONS.items() if route.destination == "caveat"
} - {"deflator_projected"} | {"currency_unmapped_omitted", "deflator_missing_omitted"}
"""A warning about the drawing itself, such as a series left out, has no code."""


def _provenance(payload: Mapping[str, object]) -> Mapping[str, object]:
    return cast("Mapping[str, object]", payload.get("provenance") or {})


def _sources(payload: Mapping[str, object]) -> list[Mapping[str, object]]:
    holder = cast("Mapping[str, object]", payload.get("description") or _provenance(payload))
    return cast("list[Mapping[str, object]]", holder.get("sources") or [])


def _plain(drawing: Mapping[str, object]) -> object:
    return json.loads(encoded(drawing))


def _visible(item: object) -> str:
    def strip(value: object) -> object:
        if isinstance(value, dict):
            return {key: strip(inner) for key, inner in value.items() if key not in _INTERNAL}
        return [strip(inner) for inner in value] if isinstance(value, list) else value

    return json.dumps(strip(item), sort_keys=True)


type Originals = Callable[[RevisionRecord], Mapping[str, object] | None]
"""`None` for a frame that is gone. Raises `MappingDeferred` for one that did not answer."""


class CardCheck(Protocol):
    """Raises `MappingDeferred` unless `/v2` draws the card on `version` as v1 draws it on `frame`,
    and returns what the two state differently. `live` marks a card following a v1 calculation or
    grouping, whose data and names change as it updates.
    """

    def __call__(
        self,
        record: RevisionRecord,
        *,
        kind: str,
        intent: Mapping[str, object],
        frame: FrameRef,
        version: Version,
        values: Mapping[str, object] | None = None,
        live: bool = False,
    ) -> frozenset[StatedDifference]: ...


@dataclass(frozen=True, slots=True)
class _Live:
    frames: LiveFrames
    labels: NamesByServer
    code_index: CodeIndex | None


class LiveCardCheck:
    """A `CardCheck` over the live stores, binding the release only when the first card needs it.

    A failed label read defers the card, since bare ids would read as differing labels. V1 named a
    calculation's codes in its labels even when every row had the same one, so a `live` card is
    compared without them too, and stays on v1 unless `/v2` shows each name somewhere.
    """

    def __init__(self, datasets: DatasetStore) -> None:
        self._datasets = datasets
        self._stack = ExitStack()
        self._live: _Live | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self._live = None
        self._stack.close()

    def _open(self) -> _Live:
        from dfo_apis.presentation.components.component_pass import LABEL_READ_MAX_SECONDS
        from dfo_apis.presentation.config import PresentationSettings
        from dfo_apis.presentation.reads.live import build_live_frame_store
        from dfo_apis.stores.database.provider import close_shared_pool
        from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
        from dfo_data_tools.indexes.binding.release import bound_served_release, current_views
        from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
        from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup, NamesByServer
        from dfo_data_tools.release.serving.service import get_release_service

        if self._live is None:
            self._stack.enter_context(bound_served_release(get_release_service()))
            self._stack.enter_context(bound_catalogue(get_catalogue_service().snapshot()))
            frames = build_live_frame_store(
                settings=PresentationSettings.from_env(), allowances=None
            )
            self._stack.callback(close_shared_pool)
            self._stack.callback(frames.graph.close)
            labels = NamesByServer(
                EnrichmentLookup(frames.graph), read_seconds=LABEL_READ_MAX_SECONDS
            )
            self._live = _Live(frames, labels, current_views().code_index)
        return self._live

    def __call__(
        self,
        record: RevisionRecord,
        *,
        kind: str,
        intent: Mapping[str, object],
        frame: FrameRef,
        version: Version,
        values: Mapping[str, object] | None = None,
        live: bool = False,
    ) -> frozenset[StatedDifference]:
        from dfo_data_tools.materialise.reads.enrichment import NamesUnread

        frames = self._open().frames
        bare: _WithoutCodes | None = None

        def compare(
            drawing: Mapping[str, object], *, led: bool
        ) -> tuple[tuple[DeferralCode, str] | None, bool]:
            differs = functools.partial(
                self._difference, record, drawn=drawing, kind=kind, version=version, led=led
            )
            found = differs(saved)
            if bare is None or found is None or found[0] != "labels_differ":
                return found, False
            if (left := differs(bare.payload)) is not None:
                return left, False
            return (None, True) if bare.named_in(drawing) else (found, False)

        try:
            drawn = self._drawn(record, kind=kind, intent=intent, version=version, values=values)
            saved = _saved_payload(record, frame, frames)
            difference, unnamed = compare(drawn, led=True)
            if live and difference is not None and difference[0] == "labels_differ":
                bare = self._without_shared_codes(record, frame, saved)
                difference, unnamed = compare(drawn, led=True)
            if difference is not None and difference[0] in _NAMED_CODES:
                # V1 did not mark values as changes or ranks and used the graph's series names.
                unled = self._drawn(
                    record, kind=kind, intent=intent, version=version, values=values, led=False
                )
                difference, unnamed = compare(unled, led=False)
        except NamesUnread as exc:
            raise MappingDeferred("labels_unread", str(exc)) from exc
        if difference is not None:
            code, place = difference
            raise MappingDeferred(
                code, f"{_named(record)} draws differently on {version.version_id} at {place}"
            )
        codes: frozenset[StatedDifference] = frozenset({"codes_unnamed"} if unnamed else ())
        return stated_differences(saved, drawn) | codes

    def _without_shared_codes(
        self, record: RevisionRecord, frame: FrameRef, saved: Mapping[str, object]
    ) -> _WithoutCodes | None:
        """`None` where v1 cannot render the card or would not repeat its `saved` drawing."""
        store = self._open().frames.frame_store
        without = _WithoutSharedCodes(store)
        try:
            again = _rendered(record, frame, store)
            bare = _rendered(record, frame, without)
        except MappingDeferred as exc:
            if exc.code == "frame_unread":
                raise
            return None
        changed = drawing_difference(
            cast("Mapping[str, object]", saved["component"]),
            cast("Mapping[str, object]", again["component"]),
            name_of=lambda _: None,
        )
        return _WithoutCodes(bare, frozenset(without.names)) if changed is None else None

    def originals(self, record: RevisionRecord) -> Mapping[str, object] | None:
        from dfo_apis.presentation.components.saved_on import original_values

        frame = cast("Mapping[str, str] | None", record.stored_intent.get("frame_ref"))
        if frame is None:
            return None
        try:
            loaded = self._open().frames.frame_store.load(frame_ref=FrameRef(**frame))
        except FrameUnavailable as exc:
            if exc.reason in TRANSIENT_FRAME_REASONS:
                raise MappingDeferred(
                    "frame_unread", f"v1 cannot read {frame['content_version']}"
                ) from exc
            return None
        return original_values(loaded)

    def _difference(
        self,
        record: RevisionRecord,
        saved: Mapping[str, object],
        *,
        drawn: Mapping[str, object],
        kind: str,
        version: Version,
        led: bool = True,
    ) -> tuple[DeferralCode, str] | None:
        labels = self._open().labels

        def name_of(ref: str) -> str | None:
            if label := labels.lookup([ref]).get(ref, {}).get("label"):
                return label
            if led:
                return variable_labels([ref], version=version).get(ref)
            return plain_labels(
                {ref: None},
                version=version,
                datasets=self._datasets,
                enrichment=cast("EnrichmentLookup", labels),
                deadline=None,
            ).get(ref)

        return drawing_difference(
            cast("Mapping[str, object]", saved["component"]),
            cast("Mapping[str, object]", drawn["component"]),
            name_of=name_of,
            # A key number names its measure in its title alone.
            titled=kind == "key_number" or isinstance(record.stored_intent.get("title"), str),
        )

    def _drawn(
        self,
        record: RevisionRecord,
        *,
        kind: str,
        intent: Mapping[str, object],
        version: Version,
        values: Mapping[str, object] | None = None,
        led: bool = True,
    ) -> Mapping[str, object]:
        """The `/v2` payload, bounded as a read serves it, with units named as v1 names them."""
        from dfo_apis.presentation.components.chart import chart_intent, draw_chart

        live = self._open()
        assert live.frames.keeping is not None
        objects = live.frames.keeping.objects
        state: dict[str, object] = {"select": {"intent": intent}}
        if isinstance(title := record.stored_intent.get("title"), str):
            state["title"] = title
        labels = cast("EnrichmentLookup", live.labels)
        try:
            if "parquet" not in version.files:
                raise SelectionRejected("version_incompatible", "The version has no frame.")
            tier, name = keeping.file_location(version, "parquet")
            with objects[tier].open_reader(name) as stream:
                chart = draw_chart(
                    stream,
                    version=version,
                    kind=kind,
                    intent=chart_intent(state),
                    datasets=self._datasets,
                    enrichment=labels,
                    stored_selection=True,
                    led=led,
                    saved_on=SavedOn(
                        FrameRef(**cast("Mapping[str, str]", record.stored_intent["frame_ref"])),
                        self._datasets,
                        lambda tier, name, size: objects[tier].open_reader(name, size=size),
                        lambda: live.code_index,
                        values=values,
                    ),
                )
            served_rows(
                labels,
                live.code_index,
                stored_rows(chart.rows),
                version=version,
                deadline=None,
                names=chart.names or None,
            )
        except SelectionRejected as exc:
            raise MappingDeferred(
                "drawing_refused",
                f"{_named(record)} is refused on {version.version_id}: {exc.reason}: {exc.detail}",
            ) from exc
        except OriginalBusy as exc:
            raise MappingDeferred("frame_unread", str(exc)) from exc
        except ArrowInvalid as exc:
            raise MappingDeferred(
                "drawing_refused", f"the frame of {version.version_id} cannot be read"
            ) from exc
        except ObjectMissing as exc:
            raise MappingDeferred(
                "frame_unread", f"the frame of {version.version_id} is not stored"
            ) from exc
        self._check_units(record, chart.rows, version=version)
        public = chart.at_revision(component_id="comp_" + "0" * 26, revision=1).public()
        return cast("Mapping[str, object]", public["resolved_payload"])

    def _check_units(
        self, record: RevisionRecord, rows: Iterable[Mapping[str, object]], *, version: Version
    ) -> None:
        from dfo_apis.datasets.serving.builds.native_units import names_another_unit
        from dfo_apis.datasets.serving.builds.price_basis import version_price_basis

        basis_of = version_price_basis(version)
        units = {
            (hashable_cell(row.get(UNIT_COLUMN)), row.get(STAT_VAR_COLUMN)): row.get(UNIT_COLUMN)
            for row in rows
        }
        for (_, stat_var), unit in units.items():
            cell = None if unit is None else unit_cell_from_json(unit)
            if names_another_unit(cell, basis_of(stat_var)):
                raise MappingDeferred(
                    "units_differ",
                    f"{_named(record)} states a unit that {version.version_id} names as another",
                )


def _named(record: RevisionRecord) -> str:
    """A log names a card by digest, since its id opens it."""
    digest = key_digest("component", record.component_id)
    return f"component digest {digest} revision {record.revision}"


def _saved_payload(
    record: RevisionRecord, frame: FrameRef, frames: LiveFrames
) -> Mapping[str, object]:
    """The stored drawing on the card's frame, else v1's render, as a refreshed share shows it."""
    if record.stored_intent.get("frame_ref") == {
        "spec_id": frame.spec_id,
        "content_version": frame.content_version,
    }:
        return record.resolved_payload
    return _rendered(record, frame, frames.frame_store)


@dataclass(frozen=True, slots=True)
class _WithoutCodes:
    payload: Mapping[str, object]
    names: frozenset[str]

    def named_in(self, drawing: Mapping[str, object]) -> bool:
        """Whether each name appears in whole words."""
        component = cast("dict[str, Any]", drawing["component"])
        columns = {column["key"] for column in component.get("columns") or ()}
        whole = [
            (component.get("title") or {}).get("text"),
            component.get("label"),
            *((component.get(axis) or {}).get("label") for axis in ("y_axis", "value_axis")),
        ]
        each = [
            *(one.get("label") or "" for one in component.get("series") or ()),
            *(
                "\n".join(label for key, label in row["dimensions"].items() if key in columns)
                for row in component.get("rows") or ()
            ),
        ]

        def said(name: str) -> bool:
            words = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
            return any(words.search(text) for text in whole if text) or (
                bool(each) and all(words.search(text) for text in each)
            )

        return all(map(said, self.names))


@dataclass(frozen=True, slots=True)
class _WithoutSharedCodes:
    """`store`, whose frames lack each code column that has one code in all rows."""

    store: FrameStore
    names: set[str] = field(default_factory=set)

    def load(self, *, frame_ref: FrameRef) -> ResolvedFrame:
        loaded = self.store.load(frame_ref=frame_ref)
        columns = cast("Sequence[str]", loaded.frame["columns"])
        rows = cast("Sequence[Sequence[object]]", loaded.frame["rows"])
        cells = {
            at: {cast("str | None", row[at]) for row in rows}
            for at, name in enumerate(columns)
            if name.startswith(STAT_VAR_PREFIX)
        }
        shared = {at: codes for at, codes in cells.items() if len(codes) == 1}
        codes = frozenset[str | None]().union(*shared.values()) - {None}
        self.names.update(loaded.labels.get(code, code) for code in codes if code)
        kept = [at for at in range(len(columns)) if at not in shared]
        document = {
            **loaded.frame,
            "columns": [columns[at] for at in kept],
            "rows": [[row[at] for at in kept] for row in rows],
        }
        view = compute_structural_view(frame=document, continuation=loaded.continuation)
        return replace(loaded, frame=document, structural_view=view)

    def pin(
        self, *, frame_ref: FrameRef, component_id: str, caller: Caller | None = None
    ) -> bool | None:
        raise RuntimeError("A comparison has no write access.")


def _rendered(record: RevisionRecord, frame: FrameRef, store: FrameStore) -> Mapping[str, object]:
    from dfo_data_tools.assembler.pipeline.render import render_on_frame

    try:
        minted = render_on_frame(
            record=record,
            target_frame=frame,
            frame_store=store,
            release_registry=BakedReleaseRegistry(),
        ).minted
        return {"component": minted.component, "provenance": minted.provenance}
    except FrameUnavailable as exc:
        code: DeferralCode = (
            "frame_unread" if exc.reason in TRANSIENT_FRAME_REASONS else "saved_drawing_unavailable"
        )
        raise MappingDeferred(code, f"v1 cannot read {frame.content_version}") from exc
    except (AssemblerRefusal, ReleaseMismatch) as exc:
        # The text of a `ReleaseMismatch` quotes the card's id.
        reason = (
            f"it was made under catalogue release {exc.catalog_version}"
            if isinstance(exc, ReleaseMismatch)
            else exc.detail
        )
        raise MappingDeferred(
            "saved_drawing_unavailable", f"v1 cannot draw {_named(record)} on {frame}: {reason}"
        ) from exc
