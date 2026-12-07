"""Checks that `render_component` draws a stored revision's intent on another frame under
the stored revision's number, pins nothing, and leaves the revision store as it was."""

from __future__ import annotations

import dataclasses

import pytest

from dfo_data_tools.assembler.core.errors import BindingInvalid, ReleaseMismatch, RevisionNotFound
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from dfo_data_tools.assembler.intents.reply import format_value
from dfo_data_tools.assembler.pipeline.describe_component import (
    get_component,
)
from dfo_data_tools.assembler.pipeline.render import (
    ComponentHoldsNoFrame,
    render_component,
)
from dfo_data_tools.assembler.pipeline.write import (
    write_component,
)
from dfo_data_tools.assembler.testing.fakes import FakeReleaseRegistry
from dfo_data_tools.assembler.testing.frames import (
    build_resolved_frame,
    malaria_ethiopia_frame_ref,
    malaria_ethiopia_rows,
)
from tests.data_tools.assembler._catalogue import with_line_chart_cap
from tests.data_tools.assembler._pipeline_support import (
    _malaria_intent,
    _multi_recipient_frame,
    _stored_resolved_frame,
)

_TARGET = FrameRef(
    spec_id=malaria_ethiopia_frame_ref().spec_id,
    content_version="cv_" + "b" * 32,
)
_TARGET_BODY = {"spec_id": _TARGET.spec_id, "content_version": _TARGET.content_version}
_MOVED_BY = 1000.0


def _moved_frame(*, recipients: tuple[str, ...] = ("country/ETH",)):
    """The malaria frame under `_TARGET` for each of `recipients`, every value `_MOVED_BY`
    higher."""
    return build_resolved_frame(
        frame_ref=_TARGET,
        role_keys=("recipient",),
        rows=[
            {**row, "recipient": recipient, "value": row["value"] + _MOVED_BY}
            for recipient in recipients
            for row in malaria_ethiopia_rows()
        ],
        labels={"country/ETH": "Ethiopia"},
    )


class _AppendRefusingStore:
    """Reads through to `inner` and fails the test on any step of the append path."""

    def __init__(self, *, inner):
        self._inner = inner

    def begin_write(self, **kwargs):
        raise AssertionError("a render opened a write")

    def allocate_component_id(self):
        raise AssertionError("a render allocated a component id")

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _create(*, frame_store, revision_store, release_registry, **overrides):
    frame, intent = _malaria_intent(**overrides)
    frame_store.put(resolved_frame=frame)
    created = write_component(
        intent=intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    return frame, created


def _values(payload) -> list[float]:
    (series,) = payload["component"]["series"]
    return [point["value"] for point in series["points"] if "value" in point]


def test_render_draws_the_stored_intent_on_the_target_frame_and_appends_nothing(
    frame_store, revision_store, release_registry
):
    frame, created = _create(
        frame_store=frame_store, revision_store=revision_store, release_registry=release_registry
    )
    frame_store.put(resolved_frame=_moved_frame())
    head_before = revision_store.read_current(component_id=created.component_id)

    rendered = render_component(
        component_id=created.component_id,
        revision=created.revision,
        target_frame=_TARGET,
        frame_store=frame_store,
        revision_store=_AppendRefusingStore(inner=revision_store),
        release_registry=release_registry,
    )

    payload = rendered.resolved_payload
    assert (rendered.component_id, rendered.revision) == (created.component_id, 1)
    assert (payload["component_id"], payload["revision"]) == (created.component_id, 1)
    assert payload["provenance"]["inputs"] == [_TARGET_BODY]
    assert payload["provenance"]["refreshed_from"] == 1
    assert _values(payload) == [value + _MOVED_BY for value in _values(created.resolved_payload)]
    assert rendered.fact_summary["series"][0]["first_value"] == format_value(
        value=412.3 + _MOVED_BY, profile=release_registry.pinned().formatter_profile
    )
    assert rendered.changed == ()
    assert (rendered.write_token, rendered.composition_write_token) == (None, None)

    assert len(revision_store._revisions[created.component_id]) == 1
    assert revision_store.read_current(component_id=created.component_id) == head_before
    assert head_before.resolved_payload["provenance"]["inputs"] == [
        {"spec_id": frame.frame_ref.spec_id, "content_version": frame.frame_ref.content_version}
    ]


def test_render_draws_the_revision_asked_for_when_a_later_one_exists(
    frame_store, revision_store, release_registry
):
    _, created = _create(
        frame_store=frame_store, revision_store=revision_store, release_registry=release_registry
    )
    revised = write_component(
        intent={"title": "A later title"},
        component_id=created.component_id,
        write_token=created.write_token,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    frame_store.put(resolved_frame=_moved_frame())

    rendered = render_component(
        component_id=created.component_id,
        revision=1,
        target_frame=_TARGET,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    assert revised.revision == 2
    assert rendered.revision == 1
    assert rendered.resolved_payload["provenance"]["refreshed_from"] == 1
    assert (
        rendered.resolved_payload["component"]["title"]
        == created.resolved_payload["component"]["title"]
    )
    assert revision_store.read_current(component_id=created.component_id).revision == 2
    # A create and a revise are not renderings of another revision.
    assert created.resolved_payload["provenance"]["refreshed_from"] is None
    assert revised.resolved_payload["provenance"]["refreshed_from"] is None


def test_repeated_renders_pin_nothing(frame_store, revision_store, release_registry):
    _, created = _create(
        frame_store=frame_store, revision_store=revision_store, release_registry=release_registry
    )
    frame_store.put(resolved_frame=_moved_frame())

    for _ in range(2):
        render_component(
            component_id=created.component_id,
            revision=1,
            target_frame=_TARGET,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        )

    assert frame_store.pins == ()


def test_a_target_frame_lacking_the_selected_series_refuses_as_a_write_does_and_pins_nothing(
    frame_store, revision_store, release_registry
):
    _, created = _create(
        frame_store=frame_store, revision_store=revision_store, release_registry=release_registry
    )
    # A target holding one recipient would draw it in Ethiopia's place.
    frame_store.put(resolved_frame=_moved_frame(recipients=("country/KEN", "country/GHA")))
    stored_intent = revision_store.read_current(component_id=created.component_id).stored_intent

    with pytest.raises(BindingInvalid) as from_write:
        write_component(
            intent={**stored_intent, "frame_ref": _TARGET_BODY},
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        )
    with pytest.raises(BindingInvalid) as from_render:
        render_component(
            component_id=created.component_id,
            revision=1,
            target_frame=_TARGET,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        )

    assert from_render.value.pointer == from_write.value.pointer == "/select/recipient"
    assert from_render.value.legal_values == from_write.value.legal_values
    assert (_TARGET, created.component_id) not in frame_store.pins


class _CompositionFailingStore:
    """Reads through to `inner` except `composition_of`, which fails as an unreachable store
    would."""

    def __init__(self, *, inner):
        self._inner = inner

    def composition_of(self, *, component_id):
        raise ConnectionError("revision store unreachable")

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_a_render_whose_composition_lookup_fails_pins_nothing(
    frame_store, revision_store, release_registry
):
    _, created = _create(
        frame_store=frame_store, revision_store=revision_store, release_registry=release_registry
    )
    frame_store.put(resolved_frame=_moved_frame())

    with pytest.raises(ConnectionError):
        render_component(
            component_id=created.component_id,
            revision=1,
            target_frame=_TARGET,
            frame_store=frame_store,
            revision_store=_CompositionFailingStore(inner=revision_store),
            release_registry=release_registry,
        )

    assert (_TARGET, created.component_id) not in frame_store.pins


def test_an_intent_stored_under_the_first_release_renders_under_the_current_one(
    frame_store, revision_store, release
):
    """The stored revision carries an older release's label and formatter profile, an intent
    of only the fields the first intent grammar had, and a bar chart payload with the axis
    names that release wrote, which a read under the current release refuses."""
    older = dataclasses.replace(
        release,
        catalog_version="2026.7.0",
        formatter_profile={**release.formatter_profile, "significant_digits": 6},
    )
    frame = _multi_recipient_frame()
    frame_store.put(resolved_frame=frame)
    created = write_component(
        intent={
            "type": "bar_chart",
            "frame_ref": {
                "spec_id": frame.frame_ref.spec_id,
                "content_version": frame.frame_ref.content_version,
            },
            "select": {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": ["country/ETH", "country/GHA", "country/KEN"],
            },
            "window": {"start": "2020", "end": "2022"},
            "title": "Malaria grants",
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=FakeReleaseRegistry(release=older),
    )
    revisions = revision_store._revisions[created.component_id]
    component = dict(revisions[0].resolved_payload["component"])
    component["x_axis"] = component.pop("category_axis")
    component["y_axis"] = component.pop("value_axis")
    revisions[0] = dataclasses.replace(
        revisions[0], resolved_payload={**revisions[0].resolved_payload, "component": component}
    )
    with pytest.raises(ReleaseMismatch):
        get_component(component_id=created.component_id, revision_store=revision_store)
    frame_store.put(resolved_frame=dataclasses.replace(frame, frame_ref=_TARGET))

    rendered = render_component(
        component_id=created.component_id,
        revision=1,
        target_frame=_TARGET,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=FakeReleaseRegistry(release=release),
    )

    assert rendered.catalog_version == release.catalog_version != "2026.7.0"
    assert rendered.resolved_payload["catalog_version"] == release.catalog_version
    assert {"category_axis", "value_axis"} <= set(rendered.resolved_payload["component"])
    assert rendered.resolved_payload["provenance"]["inputs"] == [_TARGET_BODY]
    assert revision_store.read_current(component_id=created.component_id).catalog_version == (
        "2026.7.0"
    )


@pytest.mark.parametrize("listed", [False, True], ids=["unbound", "listed"])
def test_a_line_chart_stored_over_the_series_cap_renders(
    listed, frame_store, revision_store, release
):
    """A line chart stored over the series cap renders every series it holds, whether its
    select leaves the series dimension unbound or lists more values than the cap."""
    recipients = tuple(
        f"country/C{index:02d}" for index in range(release.line_chart_max_series + 1)
    )
    frame = dataclasses.replace(
        _moved_frame(recipients=recipients), frame_ref=malaria_ethiopia_frame_ref()
    )
    frame_store.put(resolved_frame=frame)
    created = write_component(
        intent={
            "type": "line_chart",
            "frame_ref": {
                "spec_id": frame.frame_ref.spec_id,
                "content_version": frame.frame_ref.content_version,
            },
            "select": {
                "stat_var": "dcid:MalariaGrantDisbursements",
                **({"recipient": list(recipients)} if listed else {}),
            },
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=FakeReleaseRegistry(release=with_line_chart_cap(release, len(recipients))),
    )
    frame_store.put(resolved_frame=_moved_frame(recipients=recipients))

    rendered = render_component(
        component_id=created.component_id,
        revision=1,
        target_frame=_TARGET,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=FakeReleaseRegistry(release=release),
    )

    assert len(rendered.resolved_payload["component"]["series"]) == len(recipients)


def test_a_revision_minted_under_a_newer_release_refuses(frame_store, revision_store, release):
    _, created = _create(
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=FakeReleaseRegistry(
            release=dataclasses.replace(release, catalog_version="2099.1.0")
        ),
    )
    frame_store.put(resolved_frame=_moved_frame())

    with pytest.raises(ReleaseMismatch) as excinfo:
        render_component(
            component_id=created.component_id,
            revision=1,
            target_frame=_TARGET,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=FakeReleaseRegistry(release=release),
        )

    assert excinfo.value.catalog_version == "2099.1.0"
    assert frame_store.pins == ()


def test_a_note_has_no_rendering_on_a_frame(frame_store, revision_store, release_registry):
    created = write_component(
        intent={"type": "note_narration", "text": "A note."},
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    frame_store.put(resolved_frame=_moved_frame())

    with pytest.raises(ComponentHoldsNoFrame):
        render_component(
            component_id=created.component_id,
            revision=1,
            target_frame=_TARGET,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        )

    assert frame_store.pins == ()


def test_a_missing_revision_and_an_unavailable_target_frame_refuse(
    frame_store, revision_store, release_registry
):
    _, created = _create(
        frame_store=frame_store, revision_store=revision_store, release_registry=release_registry
    )

    def render(revision: int):
        return render_component(
            component_id=created.component_id,
            revision=revision,
            target_frame=_TARGET,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        )

    with pytest.raises(FrameUnavailable):
        render(1)
    frame_store.put(resolved_frame=_moved_frame())
    with pytest.raises(RevisionNotFound):
        render(2)


_CONSTANT_USD = {"currency": "USD", "prices": "constant", "base_year": 2024}


def _converted_frame(frame_ref: FrameRef, *, bases: tuple[str | None, ...]):
    """The malaria rows once per deflation basis in `bases`, at constant 2024 US dollars, a
    `None` basis as frames minted before keys named one hold it."""
    return _stored_resolved_frame(
        frame_ref=frame_ref,
        role_keys=("recipient",),
        rows=[
            {
                **row,
                "unit": _CONSTANT_USD
                if basis is None
                else {**_CONSTANT_USD, "deflation_basis": basis},
            }
            for basis in bases
            for row in malaria_ethiopia_rows()
        ],
        labels={"country/ETH": "Ethiopia"},
    )


def test_a_write_binding_a_key_without_a_basis_draws_the_frame_s_one_cell(
    frame_store, revision_store, release_registry
):
    """A fresh `select` binding `unit` to `USD/constant/2024` draws the frame's one cell for
    that currency, prices and base year, `USD/constant/2024/donor`."""
    frame = _converted_frame(malaria_ethiopia_frame_ref(), bases=("donor",))
    frame_store.put(resolved_frame=frame)
    created = write_component(
        intent={
            "type": "line_chart",
            "frame_ref": {
                "spec_id": frame.frame_ref.spec_id,
                "content_version": frame.frame_ref.content_version,
            },
            "select": {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": "country/ETH",
                "unit": "USD/constant/2024",
            },
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    (entry,) = revision_store._revisions[created.component_id][-1].series_coordinates
    assert entry["coordinates"]["unit"] == "USD/constant/2024/donor"


@pytest.mark.parametrize(
    ("bases", "refused"),
    [
        # The one unit the rebuilt frame holds stands in for the key it no longer holds.
        pytest.param(("donor",), False, id="one-unit"),
        # Two units leave the binding nothing to follow.
        pytest.param(("donor", "recipient"), True, id="two-bases"),
    ],
)
def test_a_card_bound_to_a_key_without_a_basis_renders_on_a_rebuilt_frame_of_one_unit(
    bases, refused, frame_store, revision_store, release_registry
):
    """A card whose `select` binds `unit` to `USD/constant/2024` follows the rebuilt frame's
    one unit, `USD/constant/2024/donor` (`StoredSelect` rule 4), and refuses only on a frame
    holding several."""
    stored = _converted_frame(malaria_ethiopia_frame_ref(), bases=(None,))
    frame_store.put(resolved_frame=stored)
    frame_store.put(resolved_frame=_converted_frame(_TARGET, bases=bases))
    created = write_component(
        intent={
            "type": "line_chart",
            "frame_ref": {
                "spec_id": stored.frame_ref.spec_id,
                "content_version": stored.frame_ref.content_version,
            },
            "select": {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": "country/ETH",
                "unit": "USD/constant/2024",
            },
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    def render():
        return render_component(
            component_id=created.component_id,
            revision=created.revision,
            target_frame=_TARGET,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        )

    if refused:
        with pytest.raises(BindingInvalid) as excinfo:
            render()
        assert excinfo.value.pointer == "/select/unit"
    else:
        assert _values(render().resolved_payload) == _values(created.resolved_payload)


_SECTOR = "stat_var_crsPurpose"
_SECTOR_CODES = {
    "Malaria control": "dcid:CRSPurposeCode12262",
    "Basic health care": "dcid:CRSPurposeCode122",
}


def _sector_frame(frame_ref: FrameRef, *, cells: dict[str, str], moved_by: float = 0.0):
    """The malaria rows once per sector, each sector's `stat_var_crsPurpose` cell as `cells`
    maps its label, every value `moved_by` higher and basic health care's 500 higher again."""
    return build_resolved_frame(
        frame_ref=frame_ref,
        role_keys=("recipient", _SECTOR),
        rows=[
            {
                **row,
                _SECTOR: cells[label],
                "value": row["value"] + moved_by + (label == "Basic health care") * 500,
            }
            for label in _SECTOR_CODES
            for row in malaria_ethiopia_rows()
        ],
        labels={"country/ETH": "Ethiopia"},
    )


@pytest.mark.parametrize(
    ("codes_by_label", "drawn"),
    [
        pytest.param({_SECTOR: _SECTOR_CODES}, True, id="label-of-one-code"),
        # The code index leaves out a label two codes of the code system carry.
        pytest.param(
            {_SECTOR: {"Basic health care": _SECTOR_CODES["Basic health care"]}},
            False,
            id="shared-label",
        ),
    ],
)
def test_a_card_selecting_a_sector_label_renders_on_a_frame_of_sector_dcids(
    codes_by_label, drawn, frame_store, revision_store, release_registry
):
    """A card written on a frame whose `stat_var_crsPurpose` cells held labels binds the code
    dcid its label names on a frame holding dcids (`ResolvedFrame.codes_by_label`), and a
    label the code index does not map refuses as before."""
    stored = _sector_frame(
        malaria_ethiopia_frame_ref(), cells={label: label for label in _SECTOR_CODES}
    )
    frame_store.put(resolved_frame=stored)
    frame_store.put(
        resolved_frame=dataclasses.replace(
            _sector_frame(_TARGET, cells=_SECTOR_CODES, moved_by=_MOVED_BY),
            codes_by_label=codes_by_label,
        )
    )
    created = write_component(
        intent={
            "type": "line_chart",
            "frame_ref": {
                "spec_id": stored.frame_ref.spec_id,
                "content_version": stored.frame_ref.content_version,
            },
            "select": {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": "country/ETH",
                _SECTOR: "Malaria control",
            },
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    def render():
        return render_component(
            component_id=created.component_id,
            revision=created.revision,
            target_frame=_TARGET,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        )

    if not drawn:
        with pytest.raises(BindingInvalid) as excinfo:
            render()
        assert excinfo.value.pointer == f"/select/{_SECTOR}"
        return
    rendered = render()
    assert _values(rendered.resolved_payload) == [
        value + _MOVED_BY for value in _values(created.resolved_payload)
    ]
