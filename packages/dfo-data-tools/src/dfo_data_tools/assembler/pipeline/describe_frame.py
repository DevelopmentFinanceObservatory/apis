"""The `describe_frame` readback: `get_frame_view`, called by
`dfo_data_tools.assembler.pipeline`'s facade and, through it, by the frames door. Serves
a resolved frame's structural view -- whole, one dimension in full, or
filtered by a substring query -- with no write-side dependencies at all.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import cast

from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX
from dfo_data_tools.assembler.core.errors import BindingInvalid
from dfo_data_tools.assembler.core.frame_view import dimension_columns, hashable_cell
from dfo_data_tools.assembler.core.ports import FrameRef, FrameStore, ResolvedFrame, StructuralView
from dfo_data_tools.assembler.intents.bind import selects_per_period


def get_frame_view(
    *,
    frame_ref: FrameRef,
    dimension: str | None = None,
    query: str | None = None,
    frame_store: FrameStore,
) -> Mapping[str, object]:
    """Returns the structural view, one full dimension listing, or substring-filtered listings.

    Dimension listings read frame rows. Filters match case-insensitively. Each has
    `labels`, the label of each listed value the frame's label read found
    (`ResolvedFrame.labels`, the map an observation group's label reads)."""
    resolved_frame = frame_store.load(frame_ref=frame_ref)

    if dimension is not None:
        return _dimension_values(resolved_frame=resolved_frame, dimension=dimension, query=query)
    if query is not None:
        return _structural_view_filtered(resolved_frame=resolved_frame, query=query)
    return _structural_view_payload(
        view=resolved_frame.structural_view,
        selects_per_period=selects_per_period(resolved_frame=resolved_frame),
        labels=resolved_frame.labels,
    )


def _listed_labels(values: Iterable[str], labels: Mapping[str, str]) -> dict[str, str]:
    """The label of each of `values` that `labels` names, cut to `LABEL_MAX`."""
    return {value: labels[value][:LABEL_MAX] for value in values if value in labels}


def _structural_view_payload(
    *, view: StructuralView, selects_per_period: bool, labels: Mapping[str, str]
) -> dict[str, object]:
    """`view` as the frames door serves it, with whether the frame keeps a selection of
    entities in each period (`dfo_data_tools.assembler.intents.bind.selects_per_period`)."""
    return {
        "dimensions": [
            {
                "name": one.name,
                "values": list(one.values),
                "total_count": one.total_count,
                "truncated": one.truncated,
                "plural": one.plural,
                "holds_null": one.holds_null,
            }
            for one in view.dimensions
        ],
        "period_grain": view.period_grain,
        "coverage": list(view.coverage) if view.coverage else None,
        "series_count": view.series_count,
        "selects_per_period": selects_per_period,
        "labels": _listed_labels(
            (value for one in view.dimensions for value in one.values), labels
        ),
    }


def _dimension_values(
    *, resolved_frame: ResolvedFrame, dimension: str, query: str | None
) -> dict[str, object]:
    columns = tuple(cast("Sequence[str]", resolved_frame.frame["columns"]))
    legal_dimensions = dimension_columns(columns=columns)
    if dimension not in legal_dimensions:
        raise BindingInvalid(
            pointer="/dimension",
            dimension=dimension,
            legal_values=tuple(sorted(legal_dimensions)),
            truncated=False,
            detail=f"{dimension!r} is not a dimension this frame declares",
        )
    index = columns.index(dimension)
    rows = cast("Sequence[Sequence[object]]", resolved_frame.frame["rows"])
    # Render structured units before set construction, matching `DimensionView.values`.
    # Binding preserves the raw unit object in the wire payload.
    values = sorted(
        {cast(str, hashable_cell(row[index])) for row in rows if row[index] is not None}
    )
    if query:
        needle = query.lower()
        values = [value for value in values if needle in value.lower()]
    return {
        "dimension": dimension,
        "values": values,
        "total_count": len(values),
        "labels": _listed_labels(values, resolved_frame.labels),
    }


def _structural_view_filtered(*, resolved_frame: ResolvedFrame, query: str) -> dict[str, object]:
    columns = tuple(cast("Sequence[str]", resolved_frame.frame["columns"]))
    rows = cast("Sequence[Sequence[object]]", resolved_frame.frame["rows"])
    needle = query.lower()
    dimensions = []
    matched: list[str] = []
    for name in dimension_columns(columns=columns):
        index = columns.index(name)
        # Match the rendered result text. Structured units use this same text as
        # their substring target and set key.
        texts = (cast(str, hashable_cell(row[index])) for row in rows if row[index] is not None)
        values = sorted({text for text in texts if needle in text.lower()})
        dimensions.append({"name": name, "values": values, "matched_count": len(values)})
        matched.extend(values)
    coverage = resolved_frame.structural_view.coverage
    return {
        "dimensions": dimensions,
        "period_grain": resolved_frame.structural_view.period_grain,
        "coverage": list(coverage) if coverage else None,
        "labels": _listed_labels(matched, resolved_frame.labels),
    }
