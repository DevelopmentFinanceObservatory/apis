"""Pin changed-field disclosure and reply summaries, including units, sources, and token caps."""

from __future__ import annotations

import dataclasses
from typing import cast

import pytest

from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.assembler.intents.bind import bind_all
from dfo_data_tools.assembler.intents.reply import (
    WriteReply,
    build_changed_fields,
    build_fact_summary,
    build_reply,
    series_entry,
)
from dfo_data_tools.assembler.intents.resolve import resolve_selectors
from dfo_data_tools.assembler.mint.builders import default_window
from dfo_data_tools.assembler.mint.dispatch import mint_component, stamp_envelope
from dfo_data_tools.assembler.pipeline.describe_component import get_component
from dfo_data_tools.assembler.pipeline.write import write_component
from dfo_data_tools.assembler.testing.frames import (
    build_resolved_frame,
    malaria_ethiopia_frame_ref,
    malaria_ethiopia_resolved_frame,
)
from tests.data_tools.assembler._pipeline_support import stored_resolved_frame


def _selectors():
    return [
        {
            "bindings": [
                {"dimension": "stat_var", "values": ["dcid:MalariaGrantDisbursements"]},
                {"dimension": "recipient", "values": ["country/ETH"]},
            ]
        }
    ]


_COMPONENT_ID = "cmp_0123456789abcdef"


def _envelope(minted, *, release):
    """Stamp the envelope that `build_reply` reads."""
    return stamp_envelope(minted=minted, component_id=_COMPONENT_ID, revision=1, release=release)


def _select():
    return {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"}


def _series_coordinates(series):
    """Build stored `{id, coordinates}` entries without the write pipeline."""
    return tuple({"id": one.id, "coordinates": dict(one.coordinates)} for one in series)


def _resolve_and_bind(*, window=None):
    resolved_frame = malaria_ethiopia_resolved_frame()
    series = resolve_selectors(resolved_frame=resolved_frame, selectors=_selectors(), window=window)
    effective = window or default_window(resolved_frame=resolved_frame)
    bound = bind_all(resolved_frame=resolved_frame, series=series, window=effective)
    return resolved_frame, series, bound


# -- build_changed_fields -----------------------------------------------------


def test_scalar_fields_carry_prior_and_new():
    changed = build_changed_fields(
        current_intent={"title": "old", "window": {"start": "2015", "end": "2024"}},
        patch={"title": "new"},
    )
    assert changed == (type(changed[0])(field="title", prior="old", new="new"),)


def test_select_field_carries_name_only():
    """Object-valued selections disclose the field name without prior or new values."""
    changed = build_changed_fields(
        current_intent={"select": {"recipient": "country/ETH"}},
        patch={"select": {"recipient": ["country/ETH", "country/GHA"]}},
    )
    assert len(changed) == 1
    assert changed[0].field == "select"
    assert changed[0].disclosed is False
    # The serializer omits `prior` and `new` for undisclosed fields. These `None` values stay off
    # the wire.
    assert changed[0].prior is None
    assert changed[0].new is None


def test_create_carries_no_changed_fields():
    assert build_changed_fields(current_intent=None, patch={"title": "New title"}) == ()


def test_cleared_scalar_field_carries_the_genuine_prior_and_new_none():
    changed = build_changed_fields(current_intent={"title": "Old title"}, patch={"title": None})
    # A cleared scalar discloses its real `None` value.
    assert changed[0].disclosed is True
    assert changed[0].prior == "Old title"
    assert changed[0].new is None


def test_window_field_cleared_to_null_carries_name_only():
    changed = build_changed_fields(
        current_intent={"window": {"start": "2015", "end": "2024"}}, patch={"window": None}
    )
    # Object fields disclose by name, even when cleared with `null`.
    assert changed[0].disclosed is False
    assert changed[0].prior is None
    assert changed[0].new is None


# -- build_reply / fact summary -----------------------------------------------


def test_fact_summary_series_shape_and_no_cut_below_cap(release):
    resolved_frame, series, bound = _resolve_and_bind(window={"start": "2015", "end": "2024"})
    intent = {
        "type": "line_chart",
        "frame_ref": {
            "spec_id": resolved_frame.frame_ref.spec_id,
            "content_version": resolved_frame.frame_ref.content_version,
        },
        "select": _select(),
        "window": {"start": "2015", "end": "2024"},
    }
    minted = mint_component(
        member="line_chart",
        merged_intent=intent,
        resolved_frame=resolved_frame,
        series=series,
        bound_series=bound,
        release=release,
    )
    reply = build_reply(
        composition_id=None,
        composition_revision=None,
        changed=(),
        stored_intent=intent,
        resolved_payload=_envelope(minted, release=release),
        series_coordinates=_series_coordinates(series),
        formatter_profile=release.formatter_profile,
    )
    summary = reply.fact_summary
    assert summary["series_cut"] == 0
    assert len(summary["series"]) == 1
    entry = summary["series"][0]
    assert entry["id"] == bound[0].id
    assert entry["label"] == "Ethiopia"
    assert entry["coordinates"] == dict(series[0].coordinates)
    assert entry["point_count"] == 9  # ten periods, one ("2018") missing
    assert entry["first_value"] == "412"
    assert entry["last_value"] == "442"
    assert summary["window"] == {"start": "2015", "end": "2024"}
    assert summary["change"] is None
    assert summary["source_refs"] is None


def _ethiopia_resolved_frame_with_unit(unit, *, build=build_resolved_frame):
    rows = tuple(
        {
            "stat_var": "dcid:MalariaGrantDisbursements",
            "recipient": "country/ETH",
            "time_period": period,
            "value": value,
            "unit": unit,
            "measurementMethod": None,
            "provenance": "src_oecd_dac",
        }
        for period, value in {"2020": 100.0, "2021": 110.0, "2022": 120.0}.items()
    )
    return build(
        frame_ref=malaria_ethiopia_frame_ref(),
        role_keys=("recipient",),
        rows=rows,
        labels={"country/ETH": "Ethiopia"},
    )


def test_table_and_line_chart_fact_summary_unit_agree_for_the_same_series(release):
    """Table and line-chart summaries report the same unit for identical series (#585)."""
    resolved_frame = _ethiopia_resolved_frame_with_unit("Year")
    window = {"start": "2020", "end": "2022"}
    series = resolve_selectors(resolved_frame=resolved_frame, selectors=_selectors(), window=window)
    bound = bind_all(resolved_frame=resolved_frame, series=series, window=window)

    def _fact_summary(member):
        intent = {
            "type": member,
            "frame_ref": {
                "spec_id": resolved_frame.frame_ref.spec_id,
                "content_version": resolved_frame.frame_ref.content_version,
            },
            "select": _select(),
            "window": window,
        }
        minted = mint_component(
            member=member,
            merged_intent=intent,
            resolved_frame=resolved_frame,
            series=series,
            bound_series=bound,
            release=release,
        )
        reply = build_reply(
            composition_id=None,
            composition_revision=None,
            changed=(),
            stored_intent=intent,
            resolved_payload=_envelope(minted, release=release),
            series_coordinates=_series_coordinates(series),
            formatter_profile=release.formatter_profile,
        )
        return reply.fact_summary

    line_chart_unit = _fact_summary("line_chart")["unit"]
    assert line_chart_unit == "Year"
    assert _fact_summary("table")["unit"] == line_chart_unit


@pytest.mark.parametrize(
    ("labels", "expected_unit"),
    [
        pytest.param({"CurrencyUSD": "US Dollar"}, "US Dollar", id="labelled-unit-ref"),
        pytest.param({}, "CurrencyUSD", id="unlabelled-unit-ref-stays-raw"),
    ],
)
def test_stat_card_and_its_fact_summary_carry_the_unit_label(release, labels, expected_unit):
    resolved_frame = dataclasses.replace(
        _ethiopia_resolved_frame_with_unit("CurrencyUSD"), labels=labels
    )
    window = {"start": "2020", "end": "2022"}
    series = resolve_selectors(resolved_frame=resolved_frame, selectors=_selectors(), window=window)
    bound = bind_all(resolved_frame=resolved_frame, series=series, window=window)
    intent = {
        "type": "stat_card",
        "frame_ref": {
            "spec_id": resolved_frame.frame_ref.spec_id,
            "content_version": resolved_frame.frame_ref.content_version,
        },
        "select": _select(),
        "window": window,
    }
    minted = mint_component(
        member="stat_card",
        merged_intent=intent,
        resolved_frame=resolved_frame,
        series=series,
        bound_series=bound,
        release=release,
    )
    reply = build_reply(
        composition_id=None,
        composition_revision=None,
        changed=(),
        stored_intent=intent,
        resolved_payload=_envelope(minted, release=release),
        series_coordinates=_series_coordinates(series),
        formatter_profile=release.formatter_profile,
    )

    assert minted.component["unit"] == expected_unit
    assert reply.fact_summary["unit"] == expected_unit


_PAYLOAD_UNIT_OF = {
    "line_chart": lambda component: component["series"][0]["unit"],
    "bar_chart": lambda component: component["series"][0]["unit"],
    "table": lambda component: component["rows"][0]["unit"],
    "stat_card": lambda component: component["unit"],
}


@pytest.mark.parametrize("member", sorted(_PAYLOAD_UNIT_OF))
def test_a_composed_unit_reaches_the_payload_and_the_fact_summary_in_the_catalogue_shape(
    release, member
):
    """`mint_component` validates the payload against the member's component schema."""
    resolved_frame = dataclasses.replace(
        _ethiopia_resolved_frame_with_unit(
            {"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Person"}},
            build=stored_resolved_frame,
        ),
        labels={"dcid:Count_Person": "Total population"},
    )
    expected = {
        "numerator": "USDollar",
        "denominator": {"stat_var": "dcid:Count_Person", "label": "Total population"},
    }
    window = {"start": "2020", "end": "2022"}
    series = resolve_selectors(resolved_frame=resolved_frame, selectors=_selectors(), window=window)
    bound = bind_all(resolved_frame=resolved_frame, series=series, window=window)
    intent = {
        "type": member,
        "frame_ref": {
            "spec_id": resolved_frame.frame_ref.spec_id,
            "content_version": resolved_frame.frame_ref.content_version,
        },
        "select": _select(),
        "window": window,
    }
    minted = mint_component(
        member=member,
        merged_intent=intent,
        resolved_frame=resolved_frame,
        series=series,
        bound_series=bound,
        release=release,
    )
    reply = build_reply(
        composition_id=None,
        composition_revision=None,
        changed=(),
        stored_intent=intent,
        resolved_payload=_envelope(minted, release=release),
        series_coordinates=_series_coordinates(series),
        formatter_profile=release.formatter_profile,
    )

    assert _PAYLOAD_UNIT_OF[member](minted.component) == expected
    assert reply.fact_summary["unit"] == expected


def test_a_table_words_each_composed_unit_in_its_unit_column(release):
    """One StatVar under several composed units varies in `unit`, so the table shows it as a
    column: each cell names both sides within 200 characters, where the coordinate is the
    unit's JCS key text. Two units sharing a 200-character numerator keep their own
    denominators."""
    long_ref = "R" * 304
    long_numerator = "N" * 250
    units = {
        "country/KEN": {
            "numerator": long_numerator,
            "denominator": {"stat_var": "dcid:Count_Person"},
        },
        "country/TZA": {
            "numerator": long_numerator,
            "denominator": {"stat_var": "dcid:Count_Person_Female"},
        },
        "country/ETH": {
            "numerator": "USDollar",
            "denominator": {"stat_var": "dcid:Count_Person"},
        },
        "country/UGA": {
            "numerator": {"currency": "EUR", "prices": "constant", "base_year": 2020},
            "denominator": long_ref,
        },
    }
    resolved_frame = stored_resolved_frame(
        frame_ref=malaria_ethiopia_frame_ref(),
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": "dcid:GDP",
                "recipient": recipient,
                "time_period": "2020",
                "value": 1.0,
                "unit": unit,
                "measurementMethod": None,
                "provenance": "src_oecd_dac",
            }
            for recipient, unit in units.items()
        ],
        labels={
            "USDollar": "US Dollar",
            "dcid:Count_Person": "Total population",
            "dcid:Count_Person_Female": "Female population",
        },
    )
    window = {"start": "2020", "end": "2020"}
    selectors = [{"bindings": [{"dimension": "stat_var", "values": ["dcid:GDP"]}]}]
    series = resolve_selectors(resolved_frame=resolved_frame, selectors=selectors, window=window)
    bound = bind_all(resolved_frame=resolved_frame, series=series, window=window)
    minted = mint_component(
        member="table",
        merged_intent={
            "type": "table",
            "frame_ref": {
                "spec_id": resolved_frame.frame_ref.spec_id,
                "content_version": resolved_frame.frame_ref.content_version,
            },
            "select": {"stat_var": "dcid:GDP"},
            "window": window,
        },
        resolved_frame=resolved_frame,
        series=series,
        bound_series=bound,
        release=release,
    )

    cells = {
        row["dimensions"]["recipient"]: row["dimensions"]["unit"]
        for row in minted.component["rows"]
    }
    assert cells == {
        "country/ETH": "US Dollar per Total population",
        "country/UGA": ("EUR/constant/2020 per " + long_ref)[:200],
        "country/KEN": "N" * 179 + " per Total population",
        "country/TZA": "N" * 178 + " per Female population",
    }
    assert all(len(cell) <= LABEL_MAX for cell in cells.values())


_PER_PERSON = {"stat_var": "dcid:Count_Person", "label": "Total population"}
_PER_WOMAN = {"stat_var": "dcid:Count_Person_Female", "label": "Female population"}


@pytest.mark.parametrize(
    ("first_unit", "second_unit", "expected"),
    [
        pytest.param(None, None, None, id="no-unit-control"),
        pytest.param(
            {"numerator": "US Dollar", "denominator": _PER_PERSON},
            {"denominator": dict(reversed(_PER_PERSON.items())), "numerator": "US Dollar"},
            {"numerator": "US Dollar", "denominator": _PER_PERSON},
            id="equal-composed-units-with-different-key-order",
        ),
        pytest.param(
            {"numerator": "US Dollar", "denominator": _PER_PERSON},
            {"numerator": "US Dollar", "denominator": _PER_WOMAN},
            None,
            id="composed-units-with-different-denominators",
        ),
        pytest.param("Year", "Number", None, id="different-string-units"),
        pytest.param(
            {"currency": "USD", "magnitude": "millions"},
            {"magnitude": "millions", "currency": "USD"},
            {"currency": "USD", "magnitude": "millions"},
            id="equal-structured-units-with-different-key-order",
        ),
        pytest.param(
            {"currency": "USD", "magnitude": "millions"},
            {"currency": "EUR", "magnitude": "millions"},
            None,
            id="different-structured-units",
        ),
        pytest.param(
            {"currency": "USD", "magnitude": "millions"},
            "USD",
            None,
            id="structured-and-string-units",
        ),
        pytest.param("Year", "Year", "Year", id="equal-string-units"),
    ],
)
def test_table_fact_summary_unit_matches_row_units(release, first_unit, second_unit, expected):
    """A table reports a unit only when every row agrees (#585, #646)."""
    component = {
        "type": "table",
        "rows": [
            {
                "series_id": "s1",
                "dimensions": {},
                "period": "2020",
                "value": 1.0,
                "unit": first_unit,
            },
            {
                "series_id": "s2",
                "dimensions": {},
                "period": "2021",
                "value": 2.0,
                "unit": second_unit,
            },
        ],
    }
    summary = build_fact_summary(
        component=component,
        member="table",
        stored_intent={"type": "table", "select": {"stat_var": "dcid:MalariaGrantDisbursements"}},
        formatter_profile=release.formatter_profile,
        series_coordinates=None,
        component_id="cmp_x",
        revision=1,
        changed=(),
        catalog_version=release.catalog_version,
    )

    assert summary["unit"] == expected


def _entity_mode_resolved_frame():
    data = {
        "country/ETH": {"2020": 100.0, "2021": 110.0, "2022": 120.0},
        "country/GHA": {"2020": 200.0, "2021": 210.0, "2022": 220.0},
    }
    rows = [
        {
            "stat_var": "dcid:MalariaGrantDisbursements",
            "recipient": recipient,
            "time_period": period,
            "value": value,
            "unit": None,
            "measurementMethod": None,
            "provenance": "src_oecd_dac",
        }
        for recipient, values in data.items()
        for period, value in values.items()
    ]
    return build_resolved_frame(
        frame_ref=malaria_ethiopia_frame_ref(),
        role_keys=("recipient",),
        rows=rows,
        labels={"country/ETH": "Ethiopia", "country/GHA": "Ghana"},
    )


def test_entity_mode_bar_chart_fact_summary_agrees_with_a_readback_of_the_minted_payload(release):
    """A create reply's per-series stats must describe only what the
    stored component carries. Entity-mode bar_chart mints one point per
    series at the shared observed period. The summary drawn from that
    minted `series[]` must equal what a later `get_component` readback
    rebuilds from the same stored payload (mirrored here via
    `series_entry`, the function both builds share)."""
    resolved_frame = _entity_mode_resolved_frame()
    selectors = [
        {
            "bindings": [
                {"dimension": "stat_var", "values": ["dcid:MalariaGrantDisbursements"]},
                {"dimension": "recipient", "values": ["country/ETH", "country/GHA"]},
            ]
        }
    ]
    window = {"start": "2020", "end": "2022"}
    series = resolve_selectors(resolved_frame=resolved_frame, selectors=selectors, window=window)
    bound = bind_all(resolved_frame=resolved_frame, series=series, window=window)
    intent = {
        "type": "bar_chart",
        "frame_ref": {
            "spec_id": resolved_frame.frame_ref.spec_id,
            "content_version": resolved_frame.frame_ref.content_version,
        },
        "select": {
            "stat_var": "dcid:MalariaGrantDisbursements",
            "recipient": ["country/ETH", "country/GHA"],
        },
        "window": window,
    }
    minted = mint_component(
        member="bar_chart",
        merged_intent=intent,
        resolved_frame=resolved_frame,
        series=series,
        bound_series=bound,
        release=release,
    )
    reply = build_reply(
        composition_id=None,
        composition_revision=None,
        changed=(),
        stored_intent=intent,
        resolved_payload=_envelope(minted, release=release),
        series_coordinates=_series_coordinates(series),
        formatter_profile=release.formatter_profile,
    )

    # Draws each series entry from the stored payload's own `series[]`
    # alone -- the point_count/first_value/last_value agreement this test
    # checks, independent of `coordinates` (covered separately in
    # `tests/data_tools/assembler/intents/test_readback.py`'s write-vs-readback tests).
    readback_series = [
        series_entry(
            id=one["id"],
            label=one["label"],
            coordinates={},
            points=one["points"],
            profile=release.formatter_profile,
        )
        for one in minted.component["series"]
    ]
    write_series = reply.fact_summary["series"]
    assert [s["point_count"] for s in write_series] == [1, 1]
    assert [s["point_count"] for s in write_series] == [s["point_count"] for s in readback_series]
    assert [s["first_value"] for s in write_series] == [s["first_value"] for s in readback_series]
    assert [s["last_value"] for s in write_series] == [s["last_value"] for s in readback_series]


def test_write_reply_carries_no_affordance_field():
    """The assembler pipeline is door-agnostic. `WriteReply` names no
    door's verb names, so it carries no `affordance` field. Each door
    renders its own affordance line over the reply's `component_id` (the
    REST door's own line lives in `dfo_apis.presentation.wire.reply`)."""
    assert "affordance" not in {field.name for field in dataclasses.fields(WriteReply)}


def test_token_cap_truncates_series_before_fields(release, monkeypatch):
    import dfo_data_tools.assembler.intents.reply as reply_module

    resolved_frame, series, bound = _resolve_and_bind()
    intent = {
        "type": "line_chart",
        "frame_ref": {
            "spec_id": resolved_frame.frame_ref.spec_id,
            "content_version": resolved_frame.frame_ref.content_version,
        },
        "select": _select(),
    }
    minted = mint_component(
        member="line_chart",
        merged_intent=intent,
        resolved_frame=resolved_frame,
        series=series,
        bound_series=bound,
        release=release,
    )
    monkeypatch.setattr(reply_module, "FACT_SUMMARY_TOKEN_CAP", 1)
    reply = build_reply(
        composition_id=None,
        composition_revision=None,
        changed=(),
        stored_intent=intent,
        resolved_payload=_envelope(minted, release=release),
        series_coordinates=_series_coordinates(series),
        formatter_profile=release.formatter_profile,
    )
    assert reply.fact_summary["series"] == []
    assert reply.fact_summary["series_cut"] == 1


_ORDER_STAT_VAR = "dcid:MalariaGrantDisbursements"
_ORDER_VALUES = {
    "country/ETH": {"2023": 5.0, "2024": 30.0},
    "country/GHA": {"2023": 50.0, "2024": 10.0},
    "country/KEN": {"2023": 1.0, "2024": 20.0},
}


def _order_frame():
    return build_resolved_frame(
        frame_ref=FrameRef(spec_id="spec_" + "b" * 32, content_version="cv_" + "1" * 32),
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": _ORDER_STAT_VAR,
                "recipient": recipient,
                "time_period": period,
                "value": value,
                "unit": None,
                "measurementMethod": None,
                "provenance": "src_oecd_dac",
            }
            for recipient, by_period in _ORDER_VALUES.items()
            for period, value in by_period.items()
        ],
        labels={"country/ETH": "Ethiopia", "country/GHA": "Ghana", "country/KEN": "Kenya"},
    )


def _order_write(
    frame, *, frame_store, revision_store, release_registry, select, member="bar_chart", **fields
):
    frame_store.put(resolved_frame=frame)
    intent = {
        "type": member,
        "frame_ref": {
            "spec_id": frame.frame_ref.spec_id,
            "content_version": frame.frame_ref.content_version,
        },
        "select": {"stat_var": _ORDER_STAT_VAR, **select},
        **fields,
    }
    return write_component(
        intent=intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )


@pytest.mark.parametrize(
    ("member", "period"), [("bar_chart", None), ("line_chart", None), ("line_chart", "2023")]
)
def test_a_write_and_a_readback_state_the_same_order(
    frame_store, revision_store, release_registry, member, period
):
    order = {"by": "value", "direction": "ascending", **({"period": period} if period else {})}
    created = _order_write(
        _order_frame(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        select={"recipient": list(_ORDER_VALUES)},
        member=member,
        window={"start": "2023", "end": "2024"},
        order=order,
    )

    got = get_component(component_id=created.component_id, revision_store=revision_store)

    expected_period = period or "2024"
    assert created.fact_summary["order"] == {
        "direction": "ascending",
        "period": expected_period,
        "detail": None,
    }
    assert cast("dict[str, object]", got["fact_summary"])["order"] == created.fact_summary["order"]


def test_an_unordered_chart_states_no_order(frame_store, revision_store, release_registry):
    created = _order_write(
        _order_frame(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        select={"recipient": list(_ORDER_VALUES)},
    )

    assert created.fact_summary["order"] is None


@pytest.mark.parametrize(
    ("order", "drawn_values"),
    [(None, [30.0, 20.0, 10.0]), ({"by": "value", "direction": "ascending"}, [10.0, 20.0, 30.0])],
)
def test_an_unlisted_bar_chart_draws_largest_first_unless_an_order_says_otherwise(
    frame_store, revision_store, release_registry, order, drawn_values
):
    created = _order_write(
        _order_frame(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        select={},
        window={"start": "2024", "end": "2024"},
        **({"order": order} if order else {}),
    )

    (default,) = created.fact_summary["defaults"]
    assert default["pointer"] == "/select/recipient"
    series = created.resolved_payload["component"]["series"]
    assert [one["points"][0]["value"] for one in series] == drawn_values
    assert (created.fact_summary["order"] is None) is (order is None)


def test_one_series_ranks_nothing_so_states_no_order(frame_store, revision_store, release_registry):
    created = _order_write(
        _order_frame(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        select={"recipient": "country/ETH"},
        member="line_chart",
        order={"by": "value", "direction": "ascending"},
    )

    assert created.fact_summary["order"] is None
