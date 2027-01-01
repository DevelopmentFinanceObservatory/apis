"""Stat card changes, and the change a card leaves out with a `change_left_out` warning."""

from __future__ import annotations

import jsonschema
import pytest

from dfo_data_tools.assembler.core.errors import BindingInvalid
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.assembler.mint.validate import component_registry
from dfo_data_tools.assembler.pipeline.render import render_component
from dfo_data_tools.assembler.pipeline.write import write_revision
from dfo_data_tools.assembler.testing.frames import build_resolved_frame
from tests.data_tools.assembler._pipeline_support import stat_card_intent
from tests.stored_components import create_component


def _zero_from_value_frame():
    return build_resolved_frame(
        frame_ref=FrameRef(spec_id="spec_" + "6" * 32, content_version="cv_" + "7" * 32),
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": "country/ETH",
                "time_period": period,
                "value": value,
                "unit": None,
                "measurementMethod": None,
                "provenance": "src_a",
            }
            for period, value in {"2020": 0.0, "2021": 10.0}.items()
        ],
    )


def _rising_negative_from_value_frame():
    return build_resolved_frame(
        frame_ref=FrameRef(spec_id="spec_" + "2" * 32, content_version="cv_" + "3" * 32),
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": "country/ETH",
                "time_period": period,
                "value": value,
                "unit": None,
                "measurementMethod": None,
                "provenance": "src_a",
            }
            for period, value in {"2020": -100.0, "2021": -50.0}.items()
        ],
    )


def _positive_from_value_frame():
    return build_resolved_frame(
        frame_ref=FrameRef(spec_id="spec_" + "4" * 32, content_version="cv_" + "5" * 32),
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": "country/ETH",
                "time_period": period,
                "value": value,
                "unit": None,
                "measurementMethod": None,
                "provenance": "src_a",
            }
            for period, value in {"2020": 100.0, "2021": 50.0, "2022": -50.0}.items()
        ],
    )


def _write(intent, *, frame_store, revision_store, release_registry):
    return create_component(
        intent=intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )


def _left_out_warnings(payload):
    return [
        warning
        for warning in payload["provenance"]["warnings"]
        if warning["kind"] == "change_left_out"
    ]


def _assert_valid_envelope(payload, release_registry):
    release = release_registry.pinned()
    jsonschema.Draft202012Validator(
        release.envelope_schema, registry=component_registry(release)
    ).validate(payload)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"basis": ["2018", "2024"]}, id="difference"),
        pytest.param(
            {"basis": ["2018", "2024"], "derivation": "percent_change"}, id="percent-change"
        ),
    ],
)
def test_change_over_an_unobserved_basis_period_is_left_out(
    change, frame_store, revision_store, release_registry
):
    frame, intent = stat_card_intent(change=change)
    frame_store.put(resolved_frame=frame)

    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    payload = created.resolved_payload
    component = payload["component"]
    assert "change" not in component
    assert (component["period"], component["value"]) == ("2024", 441.9)
    assert _left_out_warnings(payload) == [
        {
            "kind": "change_left_out",
            "detail": "the change from 2018 to 2024 is left out: 2018 has no value",
        }
    ]
    _assert_valid_envelope(payload, release_registry)
    stored = revision_store.read_current(component_id=created.component_id).stored_intent
    assert stored["change"] == change


def test_change_over_two_observed_periods_resolves_under_difference(
    frame_store, revision_store, release_registry
):
    frame, intent = stat_card_intent(change={"basis": ["2023", "2024"]})
    frame_store.put(resolved_frame=frame)

    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    record = revision_store.read_revision(component_id=created.component_id, revision=1)
    change = record.resolved_payload["component"]["change"]
    assert change["derivation"] == "difference"
    assert change["basis"] == ["2023", "2024"]
    assert change["value"] == pytest.approx(441.9 - 433.7)


def test_change_over_two_observed_periods_resolves_under_percent_change(
    frame_store, revision_store, release_registry
):
    """The literal catches a swapped `percent_change` divisor."""
    frame, intent = stat_card_intent(
        change={"basis": ["2023", "2024"], "derivation": "percent_change"}
    )
    frame_store.put(resolved_frame=frame)

    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    record = revision_store.read_revision(component_id=created.component_id, revision=1)
    change = record.resolved_payload["component"]["change"]
    assert change["derivation"] == "percent_change"
    assert change["basis"] == ["2023", "2024"]
    assert change["value"] == pytest.approx(1.8907078625778162)


def _negative_from_value_frame():
    """A negative earlier basis value, which `difference` does not refuse."""
    return build_resolved_frame(
        frame_ref=FrameRef(spec_id="spec_" + "8" * 32, content_version="cv_" + "9" * 32),
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": "country/ETH",
                "time_period": period,
                "value": value,
                "unit": None,
                "measurementMethod": None,
                "provenance": "src_a",
            }
            for period, value in {"2020": -50.0, "2021": 30.0}.items()
        ],
    )


def test_difference_over_a_negative_from_value_still_computes(
    frame_store, revision_store, release_registry
):
    frame = _negative_from_value_frame()
    frame_store.put(resolved_frame=frame)
    intent = {
        "type": "stat_card",
        "frame_ref": {
            "spec_id": frame.frame_ref.spec_id,
            "content_version": frame.frame_ref.content_version,
        },
        "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
        "change": {"basis": ["2020", "2021"], "derivation": "difference"},
    }

    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    record = revision_store.read_revision(component_id=created.component_id, revision=1)
    change = record.resolved_payload["component"]["change"]
    assert change["derivation"] == "difference"
    assert change["basis"] == ["2020", "2021"]
    assert change["value"] == pytest.approx(80.0)


@pytest.mark.parametrize(
    ("frame_factory", "headline"),
    [
        pytest.param(_zero_from_value_frame, 10.0, id="zero-from-value"),
        pytest.param(_rising_negative_from_value_frame, -50.0, id="negative-from-value"),
    ],
)
def test_percent_change_over_a_non_positive_from_value_is_left_out(
    frame_factory, headline, frame_store, revision_store, release_registry
):
    frame = frame_factory()
    frame_store.put(resolved_frame=frame)
    intent = {
        "type": "stat_card",
        "frame_ref": {
            "spec_id": frame.frame_ref.spec_id,
            "content_version": frame.frame_ref.content_version,
        },
        "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
        "change": {"basis": ["2020", "2021"], "derivation": "percent_change"},
    }

    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    payload = created.resolved_payload
    assert "change" not in payload["component"]
    assert (payload["component"]["period"], payload["component"]["value"]) == ("2021", headline)
    assert _left_out_warnings(payload) == [
        {
            "kind": "change_left_out",
            "detail": (
                "the change from 2020 to 2021 is left out: it cannot be computed from their values"
            ),
        }
    ]
    _assert_valid_envelope(payload, release_registry)


def _extreme_frame(values):
    return build_resolved_frame(
        frame_ref=FrameRef(spec_id="spec_" + "c" * 32, content_version="cv_" + "d" * 32),
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": "country/ETH",
                "time_period": period,
                "value": value,
                "unit": None,
                "measurementMethod": None,
                "provenance": "src_a",
            }
            for period, value in values.items()
        ],
    )


@pytest.mark.parametrize(
    ("values", "derivation"),
    [
        pytest.param({"2020": 1.7e308, "2021": -1.7e308}, "difference", id="difference"),
        pytest.param({"2020": 1e-300, "2021": 1e10}, "percent_change", id="percent-change"),
    ],
)
def test_a_change_whose_value_is_not_finite_is_left_out(
    values, derivation, frame_store, revision_store, release_registry
):
    frame = _extreme_frame(values)
    frame_store.put(resolved_frame=frame)
    intent = {
        "type": "stat_card",
        "frame_ref": {
            "spec_id": frame.frame_ref.spec_id,
            "content_version": frame.frame_ref.content_version,
        },
        "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
        "change": {"basis": ["2020", "2021"], "derivation": derivation},
    }

    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    payload = created.resolved_payload
    assert "change" not in payload["component"]
    assert payload["component"]["value"] == values["2021"]
    assert [warning["kind"] for warning in _left_out_warnings(payload)] == ["change_left_out"]
    _assert_valid_envelope(payload, release_registry)


@pytest.mark.parametrize(
    ("basis", "expected_value"),
    [
        pytest.param(["2020", "2021"], -50.0, id="smaller_to_value"),
        pytest.param(["2020", "2022"], -150.0, id="negative_to_value"),
    ],
)
def test_percent_change_over_a_positive_from_value_computes(
    basis, expected_value, frame_store, revision_store, release_registry
):
    frame = _positive_from_value_frame()
    frame_store.put(resolved_frame=frame)
    intent = {
        "type": "stat_card",
        "frame_ref": {
            "spec_id": frame.frame_ref.spec_id,
            "content_version": frame.frame_ref.content_version,
        },
        "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
        "change": {"basis": basis, "derivation": "percent_change"},
    }

    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    record = revision_store.read_revision(component_id=created.component_id, revision=1)
    change = record.resolved_payload["component"]["change"]
    assert change["derivation"] == "percent_change"
    assert change["basis"] == basis
    assert change["value"] == pytest.approx(expected_value)


def test_change_basis_outside_the_window_is_left_out(frame_store, revision_store, release_registry):
    frame, intent = stat_card_intent(
        window={"start": "2020", "end": "2024"}, change={"basis": ["2016", "2024"]}
    )
    frame_store.put(resolved_frame=frame)

    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    payload = created.resolved_payload
    assert "change" not in payload["component"]
    assert (payload["component"]["period"], payload["component"]["value"]) == ("2024", 441.9)
    assert _left_out_warnings(payload) == [
        {
            "kind": "change_left_out",
            "detail": "the change from 2016 to 2024 is left out: 2016 has no value",
        }
    ]


def test_a_label_basis_whose_end_is_unobserved_draws_the_nearest_earlier_point(
    frame_store, revision_store, release_registry
):
    """No 2018 row exists, so 2017's value shows. A later 2018 value would move the card, so it is
    `rolling`.
    """
    frame, intent = stat_card_intent(change={"basis": ["2015", "2018"]})
    frame_store.put(resolved_frame=frame)

    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    payload = created.resolved_payload
    assert "change" not in payload["component"]
    assert (payload["component"]["period"], payload["component"]["value"]) == ("2017", 431.8)
    assert _left_out_warnings(payload) == [
        {
            "kind": "change_left_out",
            "detail": "the change from 2015 to 2018 is left out: 2018 has no value",
        }
    ]
    assert created.period["period_mode"] == "rolling"
    assert (created.period["period_start"], created.period["period_end"]) == ("2017", "2017")


def _two_recipient_frame(ethiopia, *, version):
    """Kenya's values run from 2018 to 2024."""
    kenya = {str(year): float(year - 2000) for year in range(2018, 2025)}
    return build_resolved_frame(
        frame_ref=FrameRef(spec_id="spec_" + "f" * 32, content_version="cv_" + version * 32),
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": recipient,
                "time_period": period,
                "value": value,
                "unit": None,
                "measurementMethod": None,
                "provenance": "src_a",
            }
            for recipient, values in (("country/ETH", ethiopia), ("country/KEN", kenya))
            for period, value in values.items()
        ],
    )


@pytest.mark.parametrize(
    ("before", "after", "change", "headline"),
    [
        pytest.param(
            {"2022": 1.0, "2023": 2.0},
            {"2022": 1.0, "2023": 2.0, "2024": 3.0},
            {"basis": ["2022", "2024"]},
            "2023",
            id="series-lags-the-basis-end",
        ),
        pytest.param(
            {"2019": 1.0, "2024": 3.0},
            {"2018": 2.0, "2019": 1.0, "2024": 3.0},
            {"basis": ["2018", "2024"]},
            "2024",
            id="gap-at-the-basis-start",
        ),
        pytest.param(
            {"2020": 0.0, "2024": 3.0},
            {"2020": 2.0, "2024": 3.0},
            {"basis": ["2020", "2024"], "derivation": "percent_change"},
            "2024",
            id="zero-base-revised",
        ),
    ],
)
def test_a_card_that_leaves_its_change_out_is_rolling_until_data_draws_it(
    before, after, change, headline, frame_store, revision_store, release_registry
):
    """Kenya spans 2018 to 2024, so every basis lies inside the frame. The card is `rolling` while
    it leaves the change out, and `fixed` once it draws it.
    """
    first = _two_recipient_frame(before, version="6")
    next_version = _two_recipient_frame(after, version="7")
    frame_store.put(resolved_frame=first)
    frame_store.put(resolved_frame=next_version)
    intent = {**_eth_intent(first, change["basis"]), "change": change}
    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    assert "change" not in created.resolved_payload["component"]
    assert created.resolved_payload["component"]["period"] == headline
    assert created.period["period_mode"] == "rolling"
    assert (created.period["period_start"], created.period["period_end"]) == (headline, headline)

    rendered = render_component(
        component_id=created.component_id,
        revision=created.revision,
        target_frame=next_version.frame_ref,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    from_period, to_period = change["basis"]
    assert "change" in rendered.resolved_payload["component"]
    assert rendered.period["period_mode"] == "fixed"
    assert (rendered.period["period_start"], rendered.period["period_end"]) == (
        from_period,
        to_period,
    )


def test_a_basis_ending_before_every_observed_point_refuses_at_select(
    frame_store, revision_store, release_registry
):
    frame, intent = stat_card_intent(
        window={"start": "2020", "end": "2024"}, change={"basis": ["2015", "2016"]}
    )
    frame_store.put(resolved_frame=frame)

    with pytest.raises(BindingInvalid) as excinfo:
        _write(
            intent,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        )
    assert excinfo.value.pointer == "/select"


_YEARS_2022_TO_2024 = {"2022": 1.0, "2023": 2.0, "2024": 3.0}
_MONTHS_2019_TO_2020 = {
    f"{year}-{month:02d}": float(month) for year in (2019, 2020) for month in range(1, 13)
}


@pytest.mark.parametrize(
    ("values", "basis", "fault"),
    [
        pytest.param(_YEARS_2022_TO_2024, ["2022", "2026"], "outside", id="end-past-coverage"),
        pytest.param(_YEARS_2022_TO_2024, ["2020", "2024"], "outside", id="start-before-coverage"),
        pytest.param(_MONTHS_2019_TO_2020, ["2019", "2020"], "is a year", id="year-on-months"),
        pytest.param(_YEARS_2022_TO_2024, ["2022", "latest"], "not a period", id="not-a-period"),
        pytest.param(_YEARS_2022_TO_2024, ["2022", "2023-Q4"], "not a period", id="quarter"),
        pytest.param(_YEARS_2022_TO_2024, ["2022/2023", "2024"], "span", id="span-on-points"),
    ],
)
def test_a_basis_the_frame_cannot_hold_refuses_at_change_basis(
    values, basis, fault, frame_store, revision_store, release_registry
):
    frame = _eth_frame(values, version="3")
    frame_store.put(resolved_frame=frame)

    with pytest.raises(BindingInvalid) as excinfo:
        _write(
            _eth_intent(frame, basis),
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        )
    assert excinfo.value.pointer == "/change/basis"
    assert fault in excinfo.value.detail


def test_a_render_on_a_frame_not_covering_the_basis_refuses_at_change_basis(
    frame_store, revision_store, release_registry
):
    """The render's frame runs 2023 to 2025 and does not cover 2022."""
    written = _eth_frame(_YEARS_2022_TO_2024, version="4")
    later = _eth_frame({"2023": 2.0, "2024": 3.0, "2025": 4.0}, version="5")
    frame_store.put(resolved_frame=written)
    frame_store.put(resolved_frame=later)
    created = _write(
        _eth_intent(written, ["2022", "2024"]),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    with pytest.raises(BindingInvalid) as excinfo:
        render_component(
            component_id=created.component_id,
            revision=created.revision,
            target_frame=later.frame_ref,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        )
    assert excinfo.value.pointer == "/change/basis"


def _eth_intent(frame, basis):
    return {
        "type": "stat_card",
        "frame_ref": {
            "spec_id": frame.frame_ref.spec_id,
            "content_version": frame.frame_ref.content_version,
        },
        "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
        "change": {"basis": basis},
    }


def _eth_frame(values, *, version):
    return build_resolved_frame(
        frame_ref=FrameRef(spec_id="spec_" + "e" * 32, content_version="cv_" + version * 32),
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": "country/ETH",
                "time_period": period,
                "value": value,
                "unit": None,
                "measurementMethod": None,
                "provenance": "src_a",
            }
            for period, value in values.items()
        ],
    )


_DEFINED = {"2020": 100.0, "2021": 110.0, "2022": 120.0}
_LEFT_OUT = {
    "basis_unobserved": (
        {"2019": 90.0, "2021": 110.0, "2022": 120.0},
        "the change from 2020 to 2022 is left out: 2020 has no value",
    ),
    "change_undefined": (
        {"2020": 0.0, "2021": 110.0, "2022": 120.0},
        "the change from 2020 to 2022 is left out: it cannot be computed from their values",
    ),
}


@pytest.mark.parametrize("reason", list(_LEFT_OUT))
@pytest.mark.parametrize("path", ["write", "render"])
def test_a_left_out_change_warns_on_write_and_on_render(
    reason, path, frame_store, revision_store, release_registry
):
    values, detail = _LEFT_OUT[reason]
    defined = _eth_frame(_DEFINED, version="1")
    undefined = _eth_frame(values, version="2")
    frame_store.put(resolved_frame=defined)
    frame_store.put(resolved_frame=undefined)
    written_on = undefined if path == "write" else defined
    intent = {
        "type": "stat_card",
        "frame_ref": {
            "spec_id": written_on.frame_ref.spec_id,
            "content_version": written_on.frame_ref.content_version,
        },
        "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
        "change": {"basis": ["2020", "2022"], "derivation": "percent_change"},
    }
    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    def render(frame):
        return render_component(
            component_id=created.component_id,
            revision=created.revision,
            target_frame=frame.frame_ref,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        ).resolved_payload

    payload = created.resolved_payload if path == "write" else render(undefined)
    assert "change" not in payload["component"]
    assert (payload["component"]["period"], payload["component"]["value"]) == ("2022", 120.0)
    assert _left_out_warnings(payload) == [{"kind": "change_left_out", "detail": detail}]
    _assert_valid_envelope(payload, release_registry)

    drawn = render(defined)
    assert drawn["component"]["change"]["value"] == pytest.approx(20.0)
    assert _left_out_warnings(drawn) == []


def test_a_revise_removing_a_left_out_change_writes_a_revision_without_the_warning(
    frame_store, revision_store, release_registry
):
    frame, intent = stat_card_intent(change={"basis": ["2018", "2024"]})
    frame_store.put(resolved_frame=frame)
    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    revised = write_revision(
        intent={"change": None},
        component_id=created.component_id,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    assert revised.revision == 2
    assert revised.resolved_payload["component"] == created.resolved_payload["component"]
    assert _left_out_warnings(revised.resolved_payload) == []
    assert (
        "change" not in revision_store.read_current(component_id=created.component_id).stored_intent
    )


def test_change_basis_inside_the_window_computes_from_the_windowed_points(
    frame_store, revision_store, release_registry
):
    frame, intent = stat_card_intent(
        window={"start": "2020", "end": "2024"}, change={"basis": ["2020", "2024"]}
    )
    frame_store.put(resolved_frame=frame)

    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    record = revision_store.read_revision(component_id=created.component_id, revision=1)
    change = record.resolved_payload["component"]["change"]
    assert change["basis"] == ["2020", "2024"]
    assert change["value"] == pytest.approx(441.9 - 398.2)


def test_intent_without_change_mints_without_a_change_key(
    frame_store, revision_store, release_registry
):
    frame, intent = stat_card_intent()
    frame_store.put(resolved_frame=frame)

    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    record = revision_store.read_revision(component_id=created.component_id, revision=1)
    assert "change" not in record.resolved_payload["component"]


def test_minted_stat_card_change_validates_against_the_pinned_schema(
    frame_store, revision_store, release_registry
):
    frame, intent = stat_card_intent(
        change={"basis": ["2023", "2024"], "derivation": "percent_change"}
    )
    frame_store.put(resolved_frame=frame)

    created = _write(
        intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    record = revision_store.read_revision(component_id=created.component_id, revision=1)
    release = release_registry.pinned()
    registry = component_registry(release)
    jsonschema.Draft202012Validator(release.envelope_schema, registry=registry).validate(
        record.resolved_payload
    )
    jsonschema.Draft202012Validator(release.component_schemas["stat_card"]).validate(
        record.resolved_payload["component"]
    )
