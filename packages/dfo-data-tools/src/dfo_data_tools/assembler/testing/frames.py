"""Builds grammar-valid frame1 fixtures and matching `ResolvedFrame` objects.

`Frame.build` applies the same NFC, sort-key, and duplicate-grain checks as
production. `malaria_ethiopia_*` supplies the observations used by the
catalogue's worked line-chart fixture."""

from __future__ import annotations

import dataclasses
import datetime
from collections.abc import Iterable, Mapping, Sequence
from typing import cast

from dfo_frame_grammar import Frame

from dfo_data_tools.assembler.core.frame_view import compute_structural_view, frame_continuation
from dfo_data_tools.assembler.core.ports import FrameRef, ResolvedFrame
from dfo_data_tools.description.records.facts import DescriptionRecord

__all__ = [
    "FIXTURE_RETRIEVED_ON",
    "build_frame_doc",
    "build_resolved_frame",
    "malaria_ethiopia_frame_ref",
    "malaria_ethiopia_resolved_frame",
    "malaria_ethiopia_rows",
    "with_null_cells",
]

# Default `retrieved_on` for fixture frames, from the catalogue bundle's worked example.
FIXTURE_RETRIEVED_ON = datetime.date(2026, 6, 12)


def build_frame_doc(
    *, role_keys: Sequence[str], rows: Iterable[Mapping[str, object]]
) -> dict[str, object]:
    """Builds a grammar-valid frame1 document (`{frame_version, columns,
    rows}`) from row mappings keyed by column name, through
    `dfo_frame_grammar.Frame.build` -- so each fixture follows the production grammar."""
    frame = Frame.build(role_keys=role_keys, rows=rows)
    return {
        "frame_version": "frame1",
        "columns": list(frame.columns),
        "rows": [list(row) for row in frame.rows],
    }


def build_resolved_frame(
    *,
    frame_ref: FrameRef,
    role_keys: Sequence[str],
    rows: Iterable[Mapping[str, object]],
    labels: Mapping[str, str] | None = None,
    manifest: Mapping[str, object] | None = None,
    retrieved_on: datetime.date = FIXTURE_RETRIEVED_ON,
    input_records: Sequence[DescriptionRecord] = (),
) -> ResolvedFrame:
    """A `ResolvedFrame` of `rows` whose continuation and structural view follow from
    `manifest`, as `LiveFrameStore.load` derives them."""
    doc = build_frame_doc(role_keys=role_keys, rows=rows)
    manifest = manifest or {"schema_version": 1}
    continuation = frame_continuation(manifest=manifest)
    return ResolvedFrame(
        frame_ref=frame_ref,
        frame=doc,
        structural_view=compute_structural_view(frame=doc, continuation=continuation),
        manifest=manifest,
        labels=labels or {},
        retrieved_on=retrieved_on,
        input_records=input_records,
        continuation=continuation,
    )


def with_null_cells(resolved_frame: ResolvedFrame, *, column: str, value: str) -> ResolvedFrame:
    """`resolved_frame` with each `column` cell with `value` set to null, its structural
    view computed again. `Frame.build` refuses a null role cell, which a frame read from a
    stored table can have."""
    frame = resolved_frame.frame
    index = list(cast("Sequence[str]", frame["columns"])).index(column)
    rows = [
        [None if position == index and cell == value else cell for position, cell in enumerate(row)]
        for row in cast("Sequence[Sequence[object]]", frame["rows"])
    ]
    doc = {**frame, "rows": rows}
    return dataclasses.replace(
        resolved_frame,
        frame=doc,
        structural_view=compute_structural_view(
            frame=doc, continuation=resolved_frame.continuation
        ),
    )


def malaria_ethiopia_frame_ref() -> FrameRef:
    """The `frame_ref` the catalogue bundle's worked line_chart fixture
    includes (`fixtures/line_chart/intent.json`)."""
    return FrameRef(
        spec_id="spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
        content_version="cv_f4a81c22d9075e3ba61c2ee98f83b405",
    )


def malaria_ethiopia_rows() -> tuple[dict[str, object], ...]:
    """Observations for the worked line-chart observation group, excluding 2018.

    Binding derives its `status: "missing"` point from the absent row."""
    values = {
        "2015": 412.3,
        "2016": 455.1,
        "2017": 431.8,
        "2019": 410.0,
        "2020": 398.2,
        "2021": 405.6,
        "2022": 420.1,
        "2023": 433.7,
        "2024": 441.9,
    }
    return tuple(
        {
            "stat_var": "dcid:MalariaGrantDisbursements",
            "recipient": "country/ETH",
            "time_period": period,
            "value": value,
            "unit": None,
            "measurementMethod": None,
            "provenance": "src_oecd_dac",
        }
        for period, value in values.items()
    )


def malaria_ethiopia_resolved_frame() -> ResolvedFrame:
    return build_resolved_frame(
        frame_ref=malaria_ethiopia_frame_ref(),
        role_keys=("recipient",),
        rows=malaria_ethiopia_rows(),
        labels={"country/ETH": "Ethiopia"},
    )
