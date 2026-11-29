"""The frame-layout reader fills an empty enrichment cell, which the render writes for a place
the graph or the code index holds no value for, since the grammar refuses an empty role cell:
a label or ISO code with the place's own ref, a type or party field with `untyped`."""

from __future__ import annotations

import pyarrow as pa
import pytest
from dfo_frame_grammar import build_frame_from_arrow
from dfo_frame_grammar.grammar import FrameError

from datasets_api.frame_layout import frame_from_frame_layout_table
from dfo_analysis_engine.calls import admit, build_op_spec, call_verb

from .test_analysis_summed_roots import _aggregate, _post, _rig

_PLACES = ["country/KEN", "DACCountriesTotal"]


def _table(**enrichment: list[str | None]) -> pa.Table:
    """A frame-layout table of one row per `_PLACES` member, with `enrichment` columns."""
    return pa.table(
        {
            "stat_var": ["dcid:SV_A"] * len(_PLACES),
            "recipient": _PLACES,
            "time_period": ["2020"] * len(_PLACES),
            "value": [1.0, 2.0],
            "unit": ["dcid:USDollar"] * len(_PLACES),
            **{name: pa.array(cells, pa.string()) for name, cells in enrichment.items()},
        }
    )


@pytest.mark.parametrize(
    ("column", "cells", "read"),
    [
        ("recipient_label", ["Kenya", ""], ["Kenya", "DACCountriesTotal"]),
        ("recipient_label", ["Kenya", None], ["Kenya", "DACCountriesTotal"]),
        ("recipient_iso3", ["KEN", ""], ["KEN", "DACCountriesTotal"]),
        ("recipient_iso2", ["KE", None], ["KE", "DACCountriesTotal"]),
        ("recipient_type", ["Country", ""], ["Country", "untyped"]),
        ("recipient_party_kind", ["party", ""], ["party", "untyped"]),
    ],
)
def test_an_empty_enrichment_cell_reads_as_a_role_cell(
    column: str, cells: list[str | None], read: list[str]
) -> None:
    frame = frame_from_frame_layout_table(_table(**{column: cells}))

    places = frame.table.column("recipient").to_pylist()
    cells = frame.table.column(column).to_pylist()
    assert dict(zip(places, cells, strict=True)) == dict(zip(_PLACES, read, strict=True))


@pytest.mark.parametrize("cell", ["", None], ids=["empty", "null"])
def test_the_grammar_refuses_every_cell_the_reader_fills(cell: str | None) -> None:
    """The reader fills only cells the grammar refuses, empty and null alike, so no frame a
    file read as before the fill reads otherwise under the same pair."""
    table = _table(recipient_label=["Kenya", cell])

    with pytest.raises(FrameError):
        build_frame_from_arrow(table, role_keys=["recipient", "recipient_label"])


def test_a_root_with_a_label_its_render_left_empty_is_read() -> None:
    """The render writes the rig's label and ISO cells empty."""
    client, _, root = _rig()
    rendering = {"columns": ["recipient_label", "recipient_iso3"]}

    response = _post(
        client, _aggregate({**root, "rendering": rendering}, group_by=["recipient", "stat_var"])
    )

    assert response.status_code == 200, response.text


def test_a_step_over_an_iso_column_keeps_apart_the_places_with_no_code() -> None:
    """Two places with no ISO code, an aggregate and a region, stay two groups."""
    ref = {"spec_id": "spec_" + "c" * 32, "content_version": "cv_" + "3" * 32}
    frame = frame_from_frame_layout_table(
        pa.table(
            {
                "stat_var": ["dcid:SV_A"] * 3,
                "recipient": ["country/KEN", "DACCountriesTotal", "africa"],
                "time_period": ["2020"] * 3,
                "value": [1.0, 2.0, 4.0],
                "unit": ["dcid:USDollar"] * 3,
                "recipient_iso3": pa.array(["KEN", "", ""], pa.string()),
            }
        )
    )
    spec = build_op_spec(
        {
            "verb": "aggregate",
            "group_by": ["recipient_iso3", "time_period"],
            "aggregation": "sum",
            "frame_ref": ref,
        }
    )

    out = call_verb(spec, {"frame_ref": admit(frame, content_version=ref["content_version"])})

    totals = {row["recipient_iso3"]: row["value"] for row in out.frame.table.to_pylist()}
    assert totals == {"KEN": 1.0, "DACCountriesTotal": 2.0, "africa": 4.0}
