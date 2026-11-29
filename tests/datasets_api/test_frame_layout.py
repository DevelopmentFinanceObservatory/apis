"""The frame-layout reader fills an empty enrichment cell, which the render writes for a place
the graph or the code index holds no value for, since the grammar refuses an empty role cell:
a label with the place's own ref, any other field with `untyped`."""

from __future__ import annotations

import pyarrow as pa
import pytest

from datasets_api.frame_layout import frame_from_frame_layout_table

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
        ("recipient_iso3", ["KEN", ""], ["KEN", "untyped"]),
        ("recipient_iso2", ["KE", None], ["KE", "untyped"]),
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


def test_a_root_with_a_label_its_render_left_empty_is_read() -> None:
    """The render writes the rig's label and ISO cells empty."""
    client, _, root = _rig()
    rendering = {"columns": ["recipient_label", "recipient_iso3"]}

    response = _post(
        client, _aggregate({**root, "rendering": rendering}, group_by=["recipient", "stat_var"])
    )

    assert response.status_code == 200, response.text
