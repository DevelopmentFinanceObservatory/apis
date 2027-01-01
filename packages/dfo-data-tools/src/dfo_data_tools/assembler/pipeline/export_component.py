"""Export the frame rows behind a component revision's shown values as CSV, XLSX or Parquet.

Every shown `(series, period)` must match exactly one observed frame row with the card's value, or
nothing is served (`ComponentExportMismatch`). The check covers the shown file alone.

The stored revision's `created_at`, or a target frame's `retrieved_on`, dates the bundle, so one
revision always serves one file name.

Imports the `formats` extra, so the `pipeline` package does not re-export it.
"""

from __future__ import annotations

import dataclasses
import functools
import io
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time
from typing import Literal, cast

from dfo_frame_grammar import (
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
)
from dfo_frame_grammar.grammar import unit_cell_from_json

from dfo_analysis_engine.vocabulary.place_type import (
    PARTY_ROLES,
    PLACE_ROLE,
    TOTAL_KIND,
    at_one_level,
    kind_column,
    type_column,
)
from dfo_data_tools.assembler.core.cited_sources import cited_rows
from dfo_data_tools.assembler.core.frame_view import series_keys
from dfo_data_tools.assembler.core.ports import (
    FrameRef,
    FrameStore,
    ReleaseRegistry,
    ResolvedFrame,
    RevisionRecord,
    RevisionStore,
)
from dfo_data_tools.assembler.intents.bind import role_columns
from dfo_data_tools.assembler.mint.provenance import (
    UNATTRIBUTED_SOURCE_NAME,
    citation_sources_by_ref,
)
from dfo_data_tools.assembler.pipeline.render import render_on_frame
from dfo_data_tools.assembler.pipeline.stored_revision import read_stored_revision, without_title
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.materialise.download.bundle import (
    ArtifactEntry,
    BundleContext,
    BundleLinks,
    ColumnDoc,
    ComponentExport,
    MemberProvenance,
    SourceProvenance,
    assemble_component_bundle,
)
from dfo_data_tools.materialise.download.bundle_columns import (
    TableScan,
    bundle_codes,
    column_docs,
    summary_line,
)
from dfo_data_tools.materialise.download.bundle_naming import (
    RESERVED_MEMBER_SLUGS,
    bare_file_name,
    card_slug,
    revision_tag,
    zip_file_name,
)
from dfo_data_tools.materialise.download.bundle_sources import (
    composite_bundle_labels,
    composite_notes,
    source_provenance,
)
from dfo_data_tools.materialise.output.formats import (
    Rendering,
    Sink,
    Table,
    WrittenArtifact,
    table_schema_for,
    write_csv,
    write_excel,
    write_parquet,
)
from dfo_data_tools.materialise.output.projection import period_cell, period_grain
from dfo_data_tools.materialise.output.reshape import Table as ReshapeTable
from dfo_data_tools.materialise.output.unit_cells import UnitKeyAmbiguous, bind_unit_key
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

__all__ = [
    "ComponentExportFile",
    "ComponentExportMismatch",
    "ComponentHoldsNoData",
    "ComponentPredatesRowIdentities",
    "ExportFormat",
    "ShownRows",
    "component_shown_rows",
    "export_component_data",
    "export_path",
]

type ExportFormat = Literal["csv", "xlsx", "parquet"]

_WRITERS: Mapping[str, Callable[..., WrittenArtifact]] = {
    "csv": write_csv,
    "xlsx": write_excel,
    "parquet": write_parquet,
}
_SERIES_COLUMN = "series"
_LABEL_SUFFIX = "_label"
_ZIP_FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)
_DATA_MEMBER_TYPES = frozenset({"line_chart", "bar_chart", "table", "stat_card"})

type _CoordinateKey = tuple[tuple[str, object], ...]


class ComponentHoldsNoData(Exception):
    """The revision has no frame rows to export. Maps to `not_found`.

    The caller-facing `detail` may name the component. The message, which is logged, must not, since
    the id opens the component.
    """

    def __init__(self, *, component_id: str, revision: int, detail: str) -> None:
        self.component_id = component_id
        self.revision = revision
        self.detail = detail
        super().__init__(f"revision {revision} of the component has no rows to export")


class ComponentPredatesRowIdentities(ComponentHoldsNoData):
    """A table revision stored before its rows included `series_id`. Maps to `not_found`."""


class ComponentExportMismatch(Exception):
    """The frame rows do not match the shown values one for one. Maps to `internal_error`.

    The message is logged, so it leaves out the component id, which opens the component.
    """

    def __init__(self, *, component_id: str, revision: int, detail: str) -> None:
        self.component_id = component_id
        self.revision = revision
        self.detail = detail
        super().__init__(f"revision {revision}: {detail}")


@dataclass(frozen=True)
class ComponentExportFile:
    data: bytes
    media_type: str
    file_name: str


@dataclass(frozen=True)
class _ShownPoint:
    """A shown value. `value` is `None` where the payload does not state it (a change basis)."""

    series_label: str
    coordinates: _CoordinateKey
    period: str
    value: object | None


def export_path(*, component_id: str, revision: int) -> str:
    """The path that serves the revision's shown rows as CSV."""
    return f"/v2/components/{component_id}?revision={revision}&format=csv"


def export_component_data(
    *,
    component_id: str,
    revision: int,
    format: ExportFormat,
    bundle: bool,
    revision_store: RevisionStore,
    frame_store: FrameStore,
    site_url: str,
    target_frame: FrameRef | None = None,
    release_registry: ReleaseRegistry | None = None,
    untitled: bool = False,
    linked: bool = True,
) -> ComponentExportFile:
    """Render the frame rows behind revision `revision` of `component_id`.

    `site_url` has no trailing slash. `linked` false means `export_path` answers 404, so the bundle
    names no address. With `target_frame`, which needs `release_registry` and which the caller has
    already accepted as a stand-in, the rows are of a rendering on it.

    Raises `DraftNotFound`, `RevisionNotFound`, `EditConflict`, `ComponentHoldsNoData`,
    `FrameUnavailable`, `ComponentExportMismatch`, the render's refusals, and `RuntimeError` for a
    record without `created_at`.
    """
    card = _shown_card(
        component_id=component_id,
        revision=revision,
        revision_store=revision_store,
        frame_store=frame_store,
        target_frame=target_frame,
        release_registry=release_registry,
        untitled=untitled,
    )
    record, created_at, component = card.record, card.created_at, card.component
    resolved_frame = card.resolved_frame
    frame_ref, keyed, shown = card.frame_ref, card.keyed, card.shown
    table, source_cells, generated = _export_table(
        resolved_frame=resolved_frame,
        rows=_shown_rows(keyed=keyed, shown=shown, mismatch=card.mismatch),
    )

    title = _card_title(component, component_id=component_id)
    slug = card_slug(title)
    tag = revision_tag(revision)
    prepared_at = (
        created_at
        if target_frame is None or resolved_frame.retrieved_on is None
        else datetime.combine(resolved_frame.retrieved_on, time.min, tzinfo=UTC)
    )
    prepared = prepared_at.astimezone(UTC).date()
    if not bundle:
        sink = io.BytesIO()
        written = _WRITERS[format]((table,), rendering=Rendering(), sink=sink)
        return ComponentExportFile(
            data=sink.getvalue(),
            media_type=written.media_type,
            file_name=bare_file_name(slug=slug, prepared=prepared, tag=tag, extension=format),
        )

    select = cast("Mapping[str, object] | None", record.stored_intent.get("select"))
    export = ComponentExport(
        component_id=component_id,
        revision=revision,
        frame_ref={"spec_id": frame_ref.spec_id, "content_version": frame_ref.content_version},
        select=select,
        window=cast("Mapping[str, object] | None", record.stored_intent.get("window")),
    )
    # A card titled "codes" would put its data file on the codes table's path.
    data_slug = f"{slug}-2" if slug in RESERVED_MEMBER_SLUGS else slug
    data_path = f"data/{data_slug}.{format}"
    all_members = None if select is None else _all_members(select=select, keyed=keyed, shown=shown)
    all_path = f"data/{data_slug}-all-members.{format}"
    shown_description = "One row per value the card shows."
    if all_members is not None:
        shown_description += (
            f" The card shows {all_members.shown} of {all_members.members}; {all_path} holds "
            f"all {all_members.members}."
        )

    bundled_member = functools.partial(
        _bundled_member,
        format=format,
        spec_id=frame_ref.spec_id,
        title=title,
        resolved_frame=resolved_frame,
        generated=generated,
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        bundled = [
            bundled_member(
                zf,
                path=data_path,
                member_table=table,
                source_cells=source_cells,
                description=shown_description,
                partly_shown=False,
            )
        ]
        if all_members is not None:
            all_table, all_cells, _ = _export_table(
                resolved_frame=resolved_frame, rows=all_members.rows
            )
            series_column = next(name for name, column in generated.items() if column is None)
            bundled.append(
                bundled_member(
                    zf,
                    path=all_path,
                    member_table=all_table,
                    source_cells=all_cells,
                    description=(
                        "Every frame row for the card's measure at the periods it shows, "
                        f"across all {all_members.members} {all_members.dimension} values "
                        "with a value at those periods."
                        + all_members.column_note
                        + f" The {series_column} column holds the card's label on the rows "
                        "the card shows. A download without the bundle holds only the shown "
                        "rows."
                    ),
                    partly_shown=True,
                )
            )
        members = tuple(member for member, _ in bundled)
        scans = tuple(scan for _, scan in bundled)
        codes = bundle_codes(
            scans,
            known_labels=_known_labels(
                resolved_frame, sources=[source for member in members for source in member.sources]
            ),
            lookup=None,
        ).entries
        address = (
            f"{site_url}{export_path(component_id=component_id, revision=revision)}"
            if linked
            else None
        )
        files = assemble_component_bundle(
            export=export,
            members=members,
            reproducing_call=None,
            context=BundleContext(
                heading=title,
                summary=summary_line(scans[:1], codes=codes),
                slug=slug,
                version=tag,
                prepared_at=prepared_at,
                site_url=site_url,
                links=BundleLinks(version=address),
                warnings=card.warnings,
            ),
            codes=codes,
        )
        for name in sorted(files):
            zf.writestr(zipfile.ZipInfo(name, date_time=_ZIP_FIXED_DATE_TIME), files[name])
    return ComponentExportFile(
        data=archive.getvalue(),
        media_type="application/zip",
        file_name=zip_file_name(slug=slug, prepared=prepared, format=format, tag=tag),
    )


@dataclass(frozen=True)
class ShownRows:
    """The frame rows a data card shows, one per shown value in card order."""

    columns: tuple[str, ...]
    rows: tuple[Sequence[object], ...]


def component_shown_rows(
    *,
    component_id: str,
    revision: int,
    revision_store: RevisionStore,
    frame_store: FrameStore,
    target_frame: FrameRef | None = None,
    release_registry: ReleaseRegistry | None = None,
) -> ShownRows:
    """The rows `export_component_data` writes, before the `series` and label columns.

    It raises the same refusals except the writing errors, and `TypeError` for a `target_frame`
    without a `release_registry`.
    """
    card = _shown_card(
        component_id=component_id,
        revision=revision,
        revision_store=revision_store,
        frame_store=frame_store,
        target_frame=target_frame,
        release_registry=release_registry,
    )
    rows = _shown_rows(keyed=card.keyed, shown=card.shown, mismatch=card.mismatch)
    return ShownRows(
        columns=tuple(cast("Sequence[str]", card.resolved_frame.frame["columns"])),
        rows=tuple(row for _, row in rows),
    )


@dataclass(frozen=True)
class _ShownCard:
    record: RevisionRecord
    created_at: datetime
    component: Mapping[str, object]
    warnings: tuple[str, ...]
    frame_ref: FrameRef
    resolved_frame: ResolvedFrame
    keyed: _KeyedFrame
    shown: tuple[_ShownPoint, ...]
    mismatch: Callable[[str], ComponentExportMismatch]


def _shown_card(
    *,
    component_id: str,
    revision: int,
    revision_store: RevisionStore,
    frame_store: FrameStore,
    target_frame: FrameRef | None,
    release_registry: ReleaseRegistry | None,
    untitled: bool = False,
) -> _ShownCard:
    record = read_stored_revision(
        component_id=component_id, revision=revision, revision_store=revision_store
    )
    created_at = record.created_at
    if created_at is None:
        raise RuntimeError(
            f"the revision store returned revision {revision} of the component without "
            "its created_at"
        )
    component = cast("Mapping[str, object]", record.resolved_payload["component"])
    warnings = _reader_warnings(
        provenance=record.resolved_payload.get("provenance"),
        description=record.resolved_payload.get("description"),
    )
    member = cast(str, component["type"])
    if member not in _DATA_MEMBER_TYPES:
        raise ComponentHoldsNoData(
            component_id=component_id,
            revision=revision,
            detail=f"a {member} shows no data values, so it has no rows to download",
        )
    resolved_frame: ResolvedFrame | None = None
    if target_frame is not None:
        if release_registry is None:
            raise TypeError("a target_frame needs a release_registry")
        rendering = render_on_frame(
            record=without_title(record) if untitled else record,
            target_frame=target_frame,
            frame_store=frame_store,
            release_registry=release_registry,
        )
        component = rendering.minted.component
        warnings = _reader_warnings(
            provenance=rendering.minted.provenance, description=rendering.minted.description
        )
        series_coordinates = rendering.series_coordinates
        frame_ref = target_frame
        resolved_frame = rendering.resolved_frame
    elif not record.series_coordinates:
        raise ComponentHoldsNoData(
            component_id=component_id,
            revision=revision,
            detail=(
                f"revision {revision} of {component_id} was stored without its series "
                "coordinates, so its rows cannot be traced; revise the component to export it"
            ),
        )
    else:
        series_coordinates = record.series_coordinates
        frame_ref = FrameRef(**cast("Mapping[str, str]", record.stored_intent["frame_ref"]))

    if member == "table":
        rows = cast("Sequence[Mapping[str, object]]", component["rows"])
        if rows and all(row.get("series_id") is None for row in rows):
            raise ComponentPredatesRowIdentities(
                component_id=component_id,
                revision=revision,
                detail=(
                    f"revision {revision} of {component_id} predates table row identities, so "
                    "its rows cannot be traced; recreate the card to export it"
                ),
            )

    def mismatch(detail: str) -> ComponentExportMismatch:
        return ComponentExportMismatch(component_id=component_id, revision=revision, detail=detail)

    shown = _shown_points(
        component=component,
        member=member,
        series_coordinates=series_coordinates,
        mismatch=mismatch,
    )
    if resolved_frame is None:
        resolved_frame = frame_store.load(frame_ref=frame_ref)
    keyed = _keyed_frame(resolved_frame)
    shown = _bind_units(shown, keyed=keyed, mismatch=mismatch)
    return _ShownCard(
        record=record,
        created_at=created_at,
        component=component,
        warnings=warnings,
        frame_ref=frame_ref,
        resolved_frame=resolved_frame,
        keyed=keyed,
        shown=shown,
        mismatch=mismatch,
    )


def _reader_warnings(*, provenance: object, description: object) -> tuple[str, ...]:
    """The description's caveats, or else the provenance warnings that are not `provisional`."""
    if description is not None:
        caveats = cast("Mapping[str, Sequence[Mapping[str, str]]]", description).get("caveats", ())
        return tuple(caveat["text"] for caveat in caveats)
    stated = cast("Mapping[str, Sequence[Mapping[str, str]]]", provenance or {})
    return tuple(
        warning["detail"]
        for warning in stated.get("warnings", ())
        if warning["kind"] != "provisional"
    )


def _shown_points(
    *,
    component: Mapping[str, object],
    member: str,
    series_coordinates: Sequence[Mapping[str, object]],
    mismatch: Callable[[str], ComponentExportMismatch],
) -> tuple[_ShownPoint, ...]:
    coordinates_by_id = {
        cast(str, entry["id"]): _coordinate_key(cast("Mapping[str, object]", entry["coordinates"]))
        for entry in series_coordinates
    }

    def coordinates_of(series_id: str) -> _CoordinateKey:
        coordinates = coordinates_by_id.get(series_id)
        if coordinates is None:
            raise mismatch(f"series {series_id!r} has no stored coordinates")
        return coordinates

    if member == "stat_card":
        change = cast("Mapping[str, object] | None", component.get("change"))
        headline_period = cast(str, component["period"])
        periods = [headline_period, *cast("Sequence[str]", (change or {}).get("basis", ()))]
        coordinates = _coordinate_key(
            cast("Mapping[str, object]", series_coordinates[0]["coordinates"])
        )
        label = cast(str, component["label"])
        return tuple(
            _ShownPoint(
                series_label=label,
                coordinates=coordinates,
                period=period,
                value=component["value"] if period == headline_period else None,
            )
            for period in dict.fromkeys(periods)
        )

    if member == "table":
        rows = cast("Sequence[Mapping[str, object]]", component["rows"])
        if any(
            not isinstance(series_id := row.get("series_id"), str) or not series_id for row in rows
        ):
            raise mismatch("the table rows carry mixed or malformed series ids")
        dimension_order = [
            cast(str, column["key"])
            for column in cast("Sequence[Mapping[str, object]]", component["columns"])
        ]
        return tuple(
            _ShownPoint(
                series_label=_table_row_label(
                    dimensions=cast("Mapping[str, str]", row["dimensions"]),
                    column_order=dimension_order,
                ),
                coordinates=coordinates_of(cast(str, row["series_id"])),
                period=cast(str, row["period"]),
                value=row["value"],
            )
            for row in rows
            if "value" in row
        )

    return tuple(
        _ShownPoint(
            series_label=cast(str, series["label"]),
            coordinates=coordinates_of(cast(str, series["id"])),
            period=cast(str, point["period"]),
            value=point["value"],
        )
        for series in cast("Sequence[Mapping[str, object]]", component["series"])
        for point in cast("Sequence[Mapping[str, object]]", series["points"])
        if "value" in point
    )


def _card_title(component: Mapping[str, object], *, component_id: str) -> str:
    title = cast("Mapping[str, object] | None", component.get("title"))
    return cast("str | None", (title or {}).get("text")) or component_id


def _table_row_label(*, dimensions: Mapping[str, str], column_order: Sequence[str]) -> str:
    """Stored JSONB does not keep key order, so dimensions without a column follow sorted by name."""
    ordered = [name for name in column_order if name in dimensions]
    ordered += sorted(name for name in dimensions if name not in column_order)
    return " / ".join(dimensions[name] for name in ordered)


def _coordinate_key(coordinates: Mapping[str, object]) -> _CoordinateKey:
    return tuple(sorted(coordinates.items()))


type _ExportRow = tuple[str | None, Sequence[object]]
type _SourceCells = tuple[str | None, str | None]


@dataclass(frozen=True)
class _AllMembers:
    """Rows of every member of the one dimension `select` lists, at the shown periods."""

    dimension: str
    rows: tuple[_ExportRow, ...]
    shown: int
    members: int
    column_note: str


@dataclass(frozen=True)
class _KeyedFrame:
    index: Mapping[str, int]
    rows: Sequence[Sequence[object]]
    keys: Sequence[tuple[_CoordinateKey, _CoordinateKey]]


def _keyed_frame(resolved_frame: ResolvedFrame) -> _KeyedFrame:
    columns = tuple(cast("Sequence[str]", resolved_frame.frame["columns"]))
    rows = cast("Sequence[Sequence[object]]", resolved_frame.frame["rows"])
    cell_keys = series_keys(columns=columns, rows=rows, continuation=None)
    continued_keys = series_keys(
        columns=columns, rows=rows, continuation=resolved_frame.continuation
    )
    return _KeyedFrame(
        index={column: position for position, column in enumerate(columns)},
        rows=rows,
        keys=tuple(zip(cell_keys, continued_keys, strict=True)),
    )


def _bind_units(
    shown: Sequence[_ShownPoint],
    *,
    keyed: _KeyedFrame,
    mismatch: Callable[[str], ComponentExportMismatch],
) -> tuple[_ShownPoint, ...]:
    """Read each `unit` coordinate as the frame cell it binds, so coordinates stored before
    converted units named their deflation basis still match.

    Raises:
        ComponentExportMismatch: a unit the frame has under several bases.
    """
    held = frozenset(
        value
        for row_keys in keyed.keys
        for key in row_keys
        for name, value in key
        if name == UNIT_COLUMN and isinstance(value, str)
    )
    units = {
        unit for point in shown if isinstance(unit := dict(point.coordinates).get(UNIT_COLUMN), str)
    }
    try:
        bound = {unit: bind_unit_key(unit, held=held) for unit in units}
    except UnitKeyAmbiguous as exc:
        raise mismatch(str(exc)) from exc

    def rebound(point: _ShownPoint) -> _ShownPoint:
        coordinates = dict(point.coordinates)
        unit = coordinates.get(UNIT_COLUMN)
        if not isinstance(unit, str) or bound[unit] == unit:
            return point
        coordinates[UNIT_COLUMN] = bound[unit]
        return dataclasses.replace(point, coordinates=_coordinate_key(coordinates))

    return tuple(rebound(point) for point in shown)


def _shown_rows(
    *,
    keyed: _KeyedFrame,
    shown: Sequence[_ShownPoint],
    mismatch: Callable[[str], ComponentExportMismatch],
) -> tuple[_ExportRow, ...]:
    index = keyed.index
    wanted = {(point.coordinates, point.period): point for point in shown}
    if len(wanted) != len(shown):
        raise mismatch("the card shows the same series and period twice")
    matched: dict[tuple[_CoordinateKey, str], Sequence[object]] = {}
    for row, row_keys in zip(keyed.rows, keyed.keys, strict=True):
        period = cast(str, row[index[TIME_PERIOD_COLUMN]])
        for key in {(series_key, period) for series_key in row_keys}:
            if key not in wanted:
                continue
            if key in matched:
                raise mismatch(f"the frame holds two rows for period {period} of one series")
            matched[key] = row

    for key, point in wanted.items():
        row = matched.get(key)
        if row is None:
            raise mismatch(f"no frame row holds period {point.period} of {point.series_label!r}")
        if STATUS_COLUMN in index and row[index[STATUS_COLUMN]] is not None:
            raise mismatch(
                f"the frame row for {point.period} of {point.series_label!r} has no value"
            )
        if point.value is not None and row[index[VALUE_COLUMN]] != point.value:
            raise mismatch(
                f"the frame value for {point.period} of {point.series_label!r} differs from the card"
            )
    return tuple((point.series_label, matched[key]) for key, point in wanted.items())


def _all_members(
    *, select: Mapping[str, object], keyed: _KeyedFrame, shown: Sequence[_ShownPoint]
) -> _AllMembers | None:
    """The valued rows of every member of the one dimension `select` lists, at the shown periods.

    `stat_var` is limited to the card's even when unbound, so no other measure enters. Other unbound
    dimensions are free. `None` when there is not exactly one such dimension other than `stat_var`,
    or no member is left out. Whether the card's members were cut for display or chosen is not
    recorded.
    """
    listed = [name for name, value in select.items() if isinstance(value, list)]
    if len(listed) != 1 or listed[0] == STAT_VAR_COLUMN or not shown:
        return None
    (dimension,) = listed
    bound = (frozenset(select) | {STAT_VAR_COLUMN}) - {dimension}

    def fixed(key: _CoordinateKey, period: str) -> tuple[_CoordinateKey, str]:
        return tuple(item for item in key if item[0] in bound), period

    wanted = {fixed(point.coordinates, point.period) for point in shown}
    label_of = {(point.coordinates, point.period): point.series_label for point in shown}
    shown_members = {dict(point.coordinates)[dimension] for point in shown}
    index = keyed.index
    kept: list[_ExportRow] = []
    members: set[object] = set()
    for row, (own, continued) in zip(keyed.rows, keyed.keys, strict=True):
        if STATUS_COLUMN in index and row[index[STATUS_COLUMN]] is not None:
            continue
        period = cast(str, row[index[TIME_PERIOD_COLUMN]])
        if fixed(own, period) not in wanted and fixed(continued, period) not in wanted:
            continue
        member = dict(own)[dimension]
        label = label_of.get((own, period), label_of.get((continued, period)))
        kept.append((label, row))
        members.add(member)
    if len(members) <= len(shown_members):
        return None
    return _AllMembers(
        dimension=dimension,
        rows=tuple(kept),
        shown=len(shown_members),
        members=len(members),
        column_note=_column_note(dimension, index=index, rows=[row for _, row in kept]),
    )


def _column_note(
    dimension: str, *, index: Mapping[str, int], rows: Sequence[Sequence[object]]
) -> str:
    """The description's sentence naming the column that marks totals or place types, or `""`."""
    if dimension in PARTY_ROLES:
        column = kind_column(dimension)
        if column in index and any(row[index[column]] == TOTAL_KIND for row in rows):
            return f" The `{column}` column marks which rows are totals."
    elif dimension == PLACE_ROLE:
        column = type_column(dimension)
        if column in index:
            cells = {cast(str, row[index[column]]) for row in rows}
            places = {row[index[dimension]] for row in rows}
            if not at_one_level(cells, place_count=lambda: len(places)):
                return f" The `{column}` column gives each row's place type."
    return ""


def _export_table(
    *, resolved_frame: ResolvedFrame, rows: Sequence[_ExportRow]
) -> tuple[Table, tuple[_SourceCells, ...], dict[str, str | None]]:
    """The export table, the rows' distinct `_SourceCells`, and each generated column's source
    column (`None` for `series`).
    """
    columns = tuple(cast("Sequence[str]", resolved_frame.frame["columns"]))
    index = {column: position for position, column in enumerate(columns)}

    labelled = {STAT_VAR_COLUMN, *role_columns(columns=columns), PROVENANCE_COLUMN}
    taken = set(columns)
    series_column = _free_name(_SERIES_COLUMN, taken=taken)
    generated: dict[str, str | None] = {series_column: None}
    out_columns: list[str] = [series_column]
    for column in columns:
        out_columns.append(column)
        if column in labelled:
            label_column = _free_name(column + _LABEL_SUFFIX, taken=taken)
            generated[label_column] = column
            out_columns.append(label_column)

    labels = _frame_labels(resolved_frame)
    grain = period_grain(row[index[TIME_PERIOD_COLUMN]] for _, row in rows)
    out_rows: list[tuple[object, ...]] = []
    for series_label, row in rows:
        cells: list[object] = [series_label]
        for column, cell in zip(columns, row, strict=True):
            cells.append(_export_cell(column=column, cell=cell, grain=grain))
            if column in labelled:
                cells.append(labels.get(cast(str, cell), cell) if cell is not None else None)
        out_rows.append(tuple(cells))

    source_cells: tuple[_SourceCells, ...] = ()
    if PROVENANCE_COLUMN in index:
        provenance, stat_var = index[PROVENANCE_COLUMN], index[STAT_VAR_COLUMN]
        source_cells = tuple(
            dict.fromkeys(cast("_SourceCells", (row[provenance], row[stat_var])) for _, row in rows)
        )
    return (
        ReshapeTable(columns=tuple(out_columns), rows=tuple(out_rows)),
        source_cells,
        generated,
    )


def _free_name(base: str, *, taken: set[str]) -> str:
    name = base
    suffix = 2
    while name in taken:
        name = f"{base}_{suffix}"
        suffix += 1
    taken.add(name)
    return name


def _export_cell(*, column: str, cell: object, grain: str | None) -> object:
    """Give a cell the type the Datasets downloads give it."""
    if column == VALUE_COLUMN and isinstance(cell, int) and not isinstance(cell, bool):
        return float(cell)
    if column == TIME_PERIOD_COLUMN:
        return period_cell(grain, cell)
    if isinstance(cell, Mapping):
        return unit_cell_from_json(cell)
    return cell


def _bundled_member(
    zf: zipfile.ZipFile,
    *,
    path: str,
    member_table: Table,
    source_cells: Sequence[_SourceCells],
    description: str,
    partly_shown: bool,
    format: str,
    spec_id: str,
    title: str,
    resolved_frame: ResolvedFrame,
    generated: Mapping[str, str | None],
) -> tuple[MemberProvenance, TableScan]:
    scan = TableScan(
        role_columns=role_columns(columns=cast("Sequence[str]", resolved_frame.frame["columns"]))
    )
    with zf.open(zipfile.ZipInfo(path, date_time=_ZIP_FIXED_DATE_TIME), mode="w") as entry:
        written = _WRITERS[format](
            scan.observe((member_table,)), rendering=Rendering(), sink=cast(Sink, entry)
        )
    provenance = MemberProvenance(
        spec_id=spec_id,
        title=title,
        artifact=ArtifactEntry(
            path=path,
            bytes=written.size_bytes,
            digest=written.digest,
            media_type=written.media_type,
            table_schema=table_schema_for(member_table, rendering=Rendering()),
        ),
        sources=_sources(resolved_frame=resolved_frame, source_cells=source_cells),
        columns=_column_docs(scan, generated=generated, partly_shown=partly_shown),
        description=description,
        composites=composite_notes(
            tuple(dict.fromkeys(ref for ref, _ in source_cells)), index=get_index()
        ),
    )
    return provenance, scan


def _sources(
    *, resolved_frame: ResolvedFrame, source_cells: Sequence[_SourceCells]
) -> tuple[SourceProvenance, ...]:
    """One source per ref the rows are cited by; rows with no provenance cite one unattributed
    source.
    """
    cited_by_ref = citation_sources_by_ref(resolved_frame.manifest)
    return tuple(
        source_provenance(ref, cited_by_ref.get(ref))
        if ref is not None
        else SourceProvenance(ref=None, name=UNATTRIBUTED_SOURCE_NAME)
        for ref in cited_rows(resolved_frame.manifest, source_cells)
    )


def _frame_labels(resolved_frame: ResolvedFrame) -> dict[str, str]:
    """The frame's labels, with each composite's bundle name so it reads apart from its tables."""
    return {**resolved_frame.labels, **composite_bundle_labels(get_index())}


def _known_labels(
    resolved_frame: ResolvedFrame, *, sources: Sequence[SourceProvenance]
) -> dict[str, str]:
    cited_by_ref = citation_sources_by_ref(resolved_frame.manifest)
    labels = _frame_labels(resolved_frame)
    labels.update(
        (source.ref, source.name)
        for source in sources
        if source.ref is not None and source.ref in cited_by_ref
    )
    return labels


def _column_docs(
    scan: TableScan, *, generated: Mapping[str, str | None], partly_shown: bool
) -> tuple[ColumnDoc, ...]:
    docs = column_docs(scan, code_system_names={})
    # A doc names its column as written, so match `generated`'s frame names by file position.
    titles = {column: doc.title for column, doc in zip(scan.columns, docs, strict=True)}
    out: list[ColumnDoc] = []
    for column, doc in zip(scan.columns, docs, strict=True):
        if column not in generated:
            out.append(doc)
            continue
        labelled = generated[column]
        if labelled is None:
            title, description = "Series", "The card's own label for the row's series."
            if partly_shown:
                description = (
                    "The card's own label for the row's series, empty on a row the card does "
                    "not show."
                )
        else:
            noun = titles[labelled]
            title, description = f"{noun} name", f"The name of the {noun.lower()}."
        out.append(dataclasses.replace(doc, title=title, description=description, coded=False))
    return tuple(out)
