"""The frame-layout reader fills an empty enrichment cell, which the render writes for a place
the graph or the code index holds no value for, since the grammar refuses an empty role cell:
a label with the place's own ref, an ISO code, a type or a party field with `untyped`. A step
over an ISO column whose `untyped` group holds several places refuses."""

from __future__ import annotations

import pyarrow as pa
import pytest
from dfo_frame_grammar import build_frame_from_arrow
from dfo_frame_grammar.grammar import FrameError

from datasets_api.frame_layout import frame_from_frame_layout_table
from dfo_analysis_engine.calls import admit, build_op_spec, call_verb
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode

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


def _keyed_spec(verb: str, keys: list[str], ref: dict[str, str]) -> dict[str, object]:
    """A call of `verb` keyed on `keys`, with `time_period` where the verb keys periods."""
    match verb:
        case "aggregate":
            return {"group_by": [*keys, "time_period"], "aggregation": "sum"}
        case "rank":
            return {"rank_by": keys, "aggregation": "sum"}
        case _:
            return {"join_keys": keys, "right_frame_ref": ref}


@pytest.mark.parametrize(
    ("verb", "parameter"),
    [("aggregate", "group_by"), ("rank", "rank_by"), ("join", "join_keys")],
)
@pytest.mark.parametrize(
    ("places", "group_by", "refused"),
    [
        # An aggregate and a region have no ISO code: one `untyped` group of two places.
        pytest.param(["country/KEN", "DACCountriesTotal", "africa"], [], True, id="two_uncoded"),
        pytest.param(["country/KEN", "country/UGA", "africa"], [], False, id="one_uncoded"),
        pytest.param(
            ["country/KEN", "DACCountriesTotal", "africa"], ["recipient"], False, id="with_role"
        ),
    ],
)
def test_a_step_over_an_iso_column_refuses_an_untyped_group_of_several_places(
    verb: str, parameter: str, places: list[str], group_by: list[str], refused: bool
) -> None:
    """Places with no ISO code read `untyped`, so a step keyed on the column whose `untyped`
    group holds several places refuses `role_ambiguous`, naming the parameter and the role
    that keeps them apart, in every keyed verb. Keying by the role beside it passes."""
    ref = {"spec_id": "spec_" + "c" * 32, "content_version": "cv_" + "3" * 32}

    def admitted(stat_var: str) -> object:
        return admit(_iso_frame(places, stat_var), content_version=ref["content_version"])

    spec = build_op_spec(
        {"verb": verb, "frame_ref": ref, **_keyed_spec(verb, ["recipient_iso3", *group_by], ref)}
    )
    inputs = {"frame_ref": admitted("dcid:SV_A")}
    if verb == "join":
        inputs["right_frame_ref"] = admitted("dcid:SV_B")

    def call() -> object:
        return call_verb(spec, inputs)

    if not refused:
        call()
        return
    with pytest.raises(AnalysisRefused) as raised:
        call()
    assert raised.value.code is RefusalCode.ROLE_AMBIGUOUS
    fix = raised.value.refusal.fix
    assert (fix["parameter"], fix["places"]) == (parameter, ["DACCountriesTotal", "africa"])


def _iso_frame(places: list[str], stat_var: str) -> object:
    return frame_from_frame_layout_table(
        pa.table(
            {
                "stat_var": [stat_var] * 3,
                "recipient": places,
                "time_period": ["2020"] * 3,
                "value": [1.0, 2.0, 4.0],
                "unit": ["dcid:USDollar"] * 3,
                "recipient_iso3": pa.array(
                    ["KEN", "UGA" if "country/UGA" in places else "", ""], pa.string()
                ),
            }
        )
    )
