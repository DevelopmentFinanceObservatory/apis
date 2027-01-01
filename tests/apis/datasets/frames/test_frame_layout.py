"""The frame-layout reader fills an empty enrichment cell, since the grammar refuses an empty role
cell: a label with the place's ref, an ISO code, a type or a party field with `untyped`.
"""

from __future__ import annotations

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame, build_frame_from_arrow
from dfo_frame_grammar.grammar import FrameError

from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_analysis_engine.run.calls import Input, admit, build_op_spec
from dfo_analysis_engine.run.checked_calls import call_verb
from dfo_apis.datasets.frames.frame_layout import frame_from_frame_layout_table

_PLACES = ["country/KEN", "DACCountriesTotal"]


def _table(**enrichment: list[str | None]) -> pa.Table:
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
    """Only cells the grammar refuses are filled, so no frame read before the fill reads otherwise
    under the same pair.
    """
    table = _table(recipient_label=["Kenya", cell])

    with pytest.raises(FrameError):
        build_frame_from_arrow(table, role_keys=["recipient", "recipient_label"])


_REF = {"spec_id": "spec_" + "c" * 32, "content_version": "cv_" + "3" * 32}
_OTHER_REF = {"spec_id": "spec_" + "d" * 32, "content_version": "cv_" + "4" * 32}


def _keyed_spec(verb: str, keys: list[str]) -> dict[str, object]:
    match verb:
        case "aggregate":
            return {"group_by": [*keys, "time_period"], "aggregation": "sum"}
        case "rank":
            return {"rank_by": keys, "aggregation": "sum"}
        case _:
            return {"join_keys": keys, "right_frame_ref": _OTHER_REF}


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
    """A join's right input has coded places alone, so only the left input's group counts."""
    spec = build_op_spec(
        {"verb": verb, "frame_ref": _REF, **_keyed_spec(verb, ["recipient_iso3", *group_by])}
    )
    inputs = {"frame_ref": _admitted(_iso_frame(places, "dcid:SV_A"))}
    if verb == "join":
        coded = _iso_frame(["country/KEN", "country/UGA"], "dcid:SV_B")
        inputs["right_frame_ref"] = _admitted(coded, _OTHER_REF)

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


@pytest.mark.parametrize(
    ("places", "periods", "values", "entity_by", "outcome"),
    [
        # Kosovo's first year and Taiwan's last, both uncoded: one `untyped` series of two.
        pytest.param(
            ["country/XKX", "country/TWN"],
            ["2018", "2022"],
            [10.0, 30.0],
            ["recipient_iso3"],
            ["country/TWN", "country/XKX"],
            id="merged",
        ),
        pytest.param(
            ["country/XKX", "country/XKX", "country/TWN", "country/TWN"],
            ["2018", "2022", "2018", "2022"],
            [10.0, 20.0, 30.0, 60.0],
            ["recipient", "recipient_iso3"],
            {"country/TWN": 30.0, "country/XKX": 10.0},
            id="with_role",
        ),
    ],
)
def test_growth_over_an_iso_column_keeps_uncoded_places_apart(
    places: list[str],
    periods: list[str],
    values: list[float],
    entity_by: list[str],
    outcome: list[str] | dict[str, float],
) -> None:
    """Keyed on the ISO column alone, Kosovo's 2018 value and Taiwan's 2022 value would read as one
    series.
    """
    frame = _iso_frame(places, "dcid:SV_A", values=values, periods=periods)
    spec = build_op_spec(
        {
            "verb": "growth",
            "frame_ref": _REF,
            "entity_by": entity_by,
            "window_start": "2018",
            "window_end": "2022",
            "change": "absolute",
        }
    )

    def call() -> Frame:
        return call_verb(spec, {"frame_ref": _admitted(frame)}).frame

    if isinstance(outcome, dict):
        table = call().table
        grown = dict(
            zip(
                table.column("recipient").to_pylist(),
                table.column("value").to_pylist(),
                strict=True,
            )
        )
        assert grown == outcome
        return
    with pytest.raises(AnalysisRefused) as raised:
        call()
    assert raised.value.code is RefusalCode.ROLE_AMBIGUOUS
    fix = raised.value.refusal.fix
    assert (fix["parameter"], fix["places"]) == ("entity_by", outcome)


def _paired_spec(verb: str, keys: list[str]) -> tuple[dict[str, object], str]:
    match verb:
        case "join":
            return {"join_keys": keys, "right_frame_ref": _OTHER_REF}, "right_frame_ref"
        case "compare" | "sum_of":
            return {"on": {key: key for key in keys}, "right_frame_ref": _OTHER_REF}, (
                "right_frame_ref"
            )
        case _:
            return {
                "numerator_by": keys,
                "denominator_by": {key: key for key in keys},
                "denominator_frame_ref": _OTHER_REF,
            }, "denominator_frame_ref"


@pytest.mark.parametrize(
    ("verb", "parameter"),
    [
        ("join", "join_keys"),
        ("compare", "on"),
        ("sum_of", "on"),
        ("quotient_of", "numerator_by"),
        ("share_of", "numerator_by"),
    ],
)
@pytest.mark.parametrize(
    ("right_place", "keys", "outcome"),
    [
        # Each input's one uncoded place reads `untyped`, so the ISO key alone matches them.
        pytest.param(
            "DACCountriesTotal", ["recipient_iso3"], ["DACCountriesTotal", "africa"], id="other"
        ),
        pytest.param("africa", ["recipient_iso3"], ["africa"], id="same"),
        pytest.param(
            "africa", ["recipient_iso3", "recipient"], {"country/KEN", "africa"}, id="same_by_place"
        ),
        pytest.param(
            "DACCountriesTotal",
            ["recipient", "recipient_iso3"],
            {"country/KEN"},
            id="other_by_place",
        ),
    ],
)
def test_a_two_input_step_matches_an_untyped_code_only_beside_its_place(
    verb: str,
    parameter: str,
    right_place: str,
    keys: list[str],
    outcome: list[str] | set[str],
) -> None:
    left = _iso_frame(["country/KEN", "africa"], "dcid:SV_A", values=[5.0, 11.0])
    right = _iso_frame(["country/KEN", right_place], "dcid:SV_B", values=[5.0, 123.0])
    arguments, slot = _paired_spec(verb, keys)
    spec = build_op_spec({"verb": verb, "frame_ref": _REF, **arguments})
    inputs = {"frame_ref": _admitted(left), slot: _admitted(right, _OTHER_REF)}

    if isinstance(outcome, set):
        call = call_verb(spec, inputs)
        assert set(call.frame.table.column("recipient").to_pylist()) == outcome
        return
    with pytest.raises(AnalysisRefused) as raised:
        call_verb(spec, inputs)
    assert raised.value.code is RefusalCode.ROLE_AMBIGUOUS
    fix = raised.value.refusal.fix
    assert (fix["parameter"], fix["columns"], fix["available"], fix["places"]) == (
        parameter,
        ["recipient_iso3"],
        ["recipient"],
        outcome,
    )


_TWO_INPUT_VERBS = ["join", "compare", "sum_of", "quotient_of", "share_of"]


@pytest.mark.parametrize("verb", _TWO_INPUT_VERBS)
def test_a_two_input_step_keys_untyped_codes_by_period(verb: str) -> None:
    left = _iso_frame(["country/KEN", "africa"], "dcid:SV_A", periods=["2020", "2020"])
    right = _iso_frame(["country/KEN", "africa"], "dcid:SV_B", periods=["2020", "2021"])
    arguments, slot = _paired_spec(verb, ["recipient_iso3"])
    spec = build_op_spec({"verb": verb, "frame_ref": _REF, **arguments})

    call = call_verb(spec, {"frame_ref": _admitted(left), slot: _admitted(right, _OTHER_REF)})

    assert set(call.frame.table.column("recipient_iso3").to_pylist()) == {"KEN"}


@pytest.mark.parametrize("verb", _TWO_INPUT_VERBS)
def test_the_untyped_match_check_holds_no_cross_product(verb: str) -> None:
    """A million pairs of key and place strings would take some 30 MB."""

    def allocated(count: int) -> int:
        periods = [str(1000 + year) for year in range(count)]
        left = _iso_frame(["africa"] * count, "dcid:SV_A", periods=periods)
        right = _iso_frame(["africa"] * count, "dcid:SV_B", periods=periods)
        arguments, slot = _paired_spec(verb, ["recipient_iso3"])
        spec = build_op_spec({"verb": verb, "frame_ref": _REF, **arguments})
        inputs = {"frame_ref": _admitted(left), slot: _admitted(right, _OTHER_REF)}
        pool = pa.default_memory_pool()
        before = pool.total_bytes_allocated()
        with pytest.raises(AnalysisRefused) as raised:
            call_verb(spec, inputs)
        assert raised.value.code is RefusalCode.ROLE_AMBIGUOUS
        assert raised.value.refusal.fix["places"] == ["africa"]
        return pool.total_bytes_allocated() - before

    assert allocated(1000) - allocated(10) < 8_000_000


@pytest.mark.parametrize("verb", ["share_of", "quotient_of"])
def test_a_pooled_denominator_keys_no_untyped_group(verb: str) -> None:
    """With no `denominator_by`, uncoded places merge into the one total by design."""
    numerator = _iso_frame(["country/KEN", "country/UGA"], "dcid:SV_A")
    denominator = _iso_frame(["country/KEN", "DACCountriesTotal", "africa"], "dcid:SV_B")
    spec = build_op_spec(
        {
            "verb": verb,
            "frame_ref": _REF,
            "numerator_by": ["recipient_iso3"],
            "denominator_frame_ref": _OTHER_REF,
        }
    )

    call = call_verb(
        spec,
        {
            "frame_ref": _admitted(numerator),
            "denominator_frame_ref": _admitted(denominator, _OTHER_REF),
        },
    )

    assert sorted(call.frame.table.column("recipient_iso3").to_pylist()) == ["KEN", "UGA"]


# The rows of the two places with no code lie outside what each step keeps: in euros beside a unit
# pinned to US dollars, or in 2019 beside a 2020 window.
_OUTSIDE_STEP = {
    "aggregate": {"group_by": ["recipient_iso3", "time_period"], "unit": "dcid:USDollar"},
    "rank": {"rank_by": ["recipient_iso3"], "window_start": "2020", "window_end": "2020"},
    "join": {"join_keys": ["recipient_iso3"], "left_unit": "dcid:USDollar"},
    "compare": {"on": {"recipient_iso3": "recipient_iso3"}, "left_unit": "dcid:USDollar"},
    "sum_of": {"on": {"recipient_iso3": "recipient_iso3"}, "left_unit": "dcid:USDollar"},
    "share_of": {
        "numerator_by": ["recipient_iso3"],
        "denominator_by": {"recipient_iso3": "recipient_iso3"},
        "numerator_unit": "dcid:USDollar",
    },
    "quotient_of": {
        "numerator_by": ["recipient_iso3"],
        "denominator_by": {"recipient_iso3": "recipient_iso3"},
        "numerator_unit": "dcid:USDollar",
    },
}


@pytest.mark.parametrize("verb", list(_OUTSIDE_STEP))
def test_a_step_keys_untyped_groups_over_the_rows_it_keeps(verb: str) -> None:
    places = ["country/KEN", "country/UGA", "DACCountriesTotal", "africa"]
    if verb == "rank":
        left = _iso_frame(places, "dcid:SV_A", periods=["2020", "2020", "2019", "2019"])
    else:
        euros = ["dcid:USDollar", "dcid:USDollar", "dcid:Euro", "dcid:Euro"]
        left = _iso_frame(places, "dcid:SV_A", units=euros)
    inputs = {"frame_ref": _admitted(left)}
    arguments: dict[str, object] = {"verb": verb, "frame_ref": _REF, **_OUTSIDE_STEP[verb]}
    if verb in ("aggregate", "rank"):
        arguments["aggregation"] = "sum"
    else:
        slot = (
            "denominator_frame_ref" if verb in ("share_of", "quotient_of") else ("right_frame_ref")
        )
        arguments[slot] = _OTHER_REF
        right = _iso_frame(["country/KEN", "country/UGA"], "dcid:SV_B")
        inputs[slot] = _admitted(right, _OTHER_REF)

    call = call_verb(build_op_spec(arguments), inputs)

    assert "untyped" not in call.frame.table.column("recipient_iso3").to_pylist()


def _admitted(frame: Frame, ref: dict[str, str] = _REF) -> Input:
    return admit(frame, content_version=ref["content_version"])


def _iso_frame(
    places: list[str],
    stat_var: str,
    *,
    values: list[float] | None = None,
    periods: list[str] | None = None,
    units: list[str] | None = None,
) -> Frame:
    codes = {"country/KEN": "KEN", "country/UGA": "UGA"}
    return frame_from_frame_layout_table(
        pa.table(
            {
                "stat_var": [stat_var] * len(places),
                "recipient": places,
                "time_period": periods or ["2020"] * len(places),
                "value": values or [float(i + 1) for i in range(len(places))],
                "unit": units or ["dcid:USDollar"] * len(places),
                "recipient_iso3": pa.array([codes.get(p, "") for p in places], pa.string()),
            }
        )
    )
