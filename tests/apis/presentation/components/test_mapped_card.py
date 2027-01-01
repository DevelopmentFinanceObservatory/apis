"""The intent of a mapped v1 card, and the comparison of its two drawings."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, replace
from importlib.resources import files
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.presentation.components import chart, mapped_card
from dfo_apis.presentation.components.chart import draw_chart
from dfo_apis.presentation.components.mapped_card import (
    CARD_KINDS,
    INTENT_FIELDS,
    MappingDeferred,
    drawing_difference,
    mapped_intent,
    stated_differences,
)
from dfo_data_tools.assembler.core.frame_view import compute_structural_view
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from dfo_data_tools.assembler.mint.provenance import WARNING_KIND_BY_CODE
from dfo_data_tools.assembler.pipeline import render
from dfo_data_tools.assembler.pipeline.write import require_release_not_behind
from dfo_data_tools.platform.telemetry.job_output import key_digest
from tests.apis.presentation.components.test_chart import _VAR, source


def _line(**changes: object) -> dict[str, Any]:
    return {
        "type": "line_chart",
        "title": {"text": "Aid", "authorship": "model"},
        "series": [
            {
                "id": f"s_{name}",
                "label": name,
                "unit": "InternationalDollar",
                "points": [{"period": "2023", "value": 1}, {"period": "2024", "value": value}],
            }
            for name, value in (("Kenya", 2.5), ("Uganda", 3))
        ],
        **changes,
    }


def _set(drawing: dict, path: str, value: object) -> dict:
    changed = copy.deepcopy(drawing)
    *parents, last = [int(key) if key.isdigit() else key for key in path.split("/")]
    target = changed
    for key in parents:
        target = target[key]
    target[last] = value
    return changed


_NAMES = {"InternationalDollar": "International dollar"}


@pytest.mark.parametrize(
    ("path", "value", "code"),
    [
        ("series/0/id", "s_other", None),
        ("series/0/points/0/value", 1.0, None),
        ("series/0/unit", "International dollar", None),
        ("scale", "linear", None),
        ("series/0/points/1/value", 2.6, "values_differ"),
        ("series/0/points", [{"period": "2023", "value": 1}], "values_differ"),
        ("series/0/points/1/period", "2025", "periods_differ"),
        ("series/0/label", "Republic of Kenya", "labels_differ"),
        ("series/0/label", "kenya", None),
        ("series/0/label", "KENYA", "labels_differ"),
        ("title/text", "Loans", "labels_differ"),
        ("series/0/unit", "US dollar", "units_differ"),
        ("series/0/unit", "internationalDollar", "units_differ"),
        ("series/0/unit", None, "units_differ"),
        ("series/0/unit", {"currency": "USD", "magnitude": "Million"}, "units_differ"),
        ("series/0/points/0/status", "estimated", "values_differ"),
        ("series", _line()["series"][::-1], "order_differs"),
        ("type", "bar_chart", "settings_differ"),
    ],
)
def test_a_difference_a_reader_could_see_is_named(path, value, code):
    found = drawing_difference(_line(), _set(_line(), path, value), name_of=_NAMES.get)
    assert (found and found[0]) == code


def test_a_key_number_that_gains_a_change_shows_another_figure():
    saved = {"type": "stat_card", "value": 2}
    drawn = {**saved, "change": {"value": 1, "basis": ["2023", "2024"]}}
    assert drawing_difference(saved, drawn, name_of=_NAMES.get) == ("values_differ", "/change")


_MEASURE = "Malaria grant disbursements " * 5


@pytest.mark.parametrize(
    ("saved_title", "code"),
    [
        (f"{_MEASURE} — {_MEASURE}"[:200], None),
        (f"{_MEASURE} — Kenya", "labels_differ"),
    ],
)
def test_a_key_number_titled_with_its_measure_twice_maps_to_the_measure_once(saved_title, code):
    saved, drawn = (
        {"type": "stat_card", "title": {"text": text}, "value": 2}
        for text in (saved_title, _MEASURE)
    )
    found = drawing_difference(saved, drawn, name_of=_NAMES.get)
    assert (found and found[0]) == code


def test_a_unit_that_gains_a_member_is_another_unit():
    saved = _set(_line(), "series/0/unit", {"currency": "USD"})
    drawn = _set(_line(), "series/0/unit", {"currency": "USD", "magnitude": "Million"})
    found = drawing_difference(saved, drawn, name_of=_NAMES.get)
    assert found == ("units_differ", "/series/0/unit/magnitude")


_SOURCE = {"id": "src_a", "ref": "dc/a", "name": "A"}
_GAP = {"kind": "coverage_gap", "detail": "2020 has no value"}


def _payload(sources=(_SOURCE,), warnings=(_GAP,), **described) -> dict:
    return {"provenance": {"sources": [*sources], "warnings": [*warnings]}, **described}


@pytest.mark.parametrize(
    ("saved", "stated"),
    [
        (_payload(), set()),
        (_payload(sources=[{"id": "other", "ref": "dc/a", "name": "Renamed"}]), set()),
        (_payload(sources=[{"id": "other", "name": "A"}]), set()),
        (_payload(sources=[{"id": "src_a", "ref": "dc/b", "name": "A"}]), {"sources_differ"}),
        (_payload(sources=[], warnings=[]), {"sources_differ", "warnings_differ"}),
        (_payload(warnings=[{**_GAP, "detail": "2021 has no value"}]), {"warnings_differ"}),
        # A card with a description states its sources and warnings there, in other words.
        (
            {
                "provenance": {},
                "description": {
                    "sources": [{"ref": "dc/a", "label": "A"}],
                    "caveats": [{"kind": "coverage_gap", "text": "A gap."}],
                },
            },
            set(),
        ),
        (
            {"provenance": {}, "description": {"sources": [], "caveats": []}},
            {"sources_differ", "warnings_differ"},
        ),
    ],
)
def test_what_two_drawings_state_about_their_data_is_compared_by_identity(saved, stated):
    assert stated_differences(saved, _payload()) == stated


@pytest.mark.parametrize(
    ("caveats", "codes", "differ"),
    [
        (["reporters_summed"], ["reporters_summed"], False),
        (["reporters_combined"], ["reporters_combined"], False),
        (["coverage_gap"], ["currency_unmapped_omitted"], False),
        # The description states these as steps, as a gap, or not at all.
        ([], ["facet_default_selected", "stat_vars_summed"], False),
        ([], ["revision_unavailable", "processing_level_undeclared"], False),
        ([], ["coverage_below_scope"], False),
        (["estimated"], [], False),
        ([], ["deflator_projected"], False),
        # A series that a drawing leaves out has a warning without a code.
        (["coverage_gap"], [None], False),
        ([], [None], True),
        ([], ["reporters_summed"], True),
        (["coverage_gap"], [], True),
    ],
)
def test_a_description_and_warnings_differ_only_on_what_both_can_state(caveats, codes, differ):
    description = {"sources": [_SOURCE], "caveats": [{"kind": kind} for kind in caveats]}
    warnings = [
        {"kind": WARNING_KIND_BY_CODE[code], "code": code, "detail": "d"} if code else _GAP
        for code in codes
    ]
    found = stated_differences({"description": description}, _payload(warnings=warnings))
    assert found == ({"warnings_differ"} if differ else set())


def test_a_name_the_graph_no_longer_gives_and_a_setting_v2_leaves_out_are_differences():
    named = _set(_line(), "series/0/unit", "International dollar")
    renamed = drawing_difference(named, _line(), name_of=_NAMES.get)
    unscaled = drawing_difference(_line(scale="log"), _line(), name_of=_NAMES.get)
    assert renamed is not None and renamed[0] == "units_differ"
    assert unscaled is not None and unscaled[0] == "settings_differ"


def test_every_field_a_v1_card_can_store_has_a_place_and_any_other_defers():
    path = files("dfo_spec_kit_components") / "catalogue" / "schemas" / "intent.v0.json"
    definitions = json.loads(path.read_text())["$defs"]
    for member, kind in CARD_KINDS.items():
        if kind in INTENT_FIELDS:
            fields = set(definitions[member]["properties"])
            assert fields - {"type", "frame_ref", "title"} == INTENT_FIELDS[kind], member
    stored = {"type": "table", "frame_ref": {}, "title": "T", "order": {"by": "value"}}
    assert mapped_intent("table", stored) == {"order": {"by": "value"}}
    with pytest.raises(MappingDeferred) as refused:
        mapped_intent("table", {**stored, "scale": "log"})
    assert refused.value.code == "intent_unsupported"


def test_a_card_from_a_newer_release_is_named_by_its_digest(monkeypatch):
    """The refusal of v1's render quotes the card's id, which opens the card."""
    record = SimpleNamespace(
        component_id="cmp_legacy", revision=3, catalog_version="2099.1.0", stored_intent={}
    )
    monkeypatch.setattr(
        render,
        "render_on_frame",
        lambda *, record, release_registry, **_: require_release_not_behind(
            head=record, release=release_registry.pinned()
        ),
    )
    with pytest.raises(MappingDeferred) as raised:
        mapped_card._saved_payload(
            cast(Any, record),
            FrameRef("a_dataset", "cv_a"),
            cast(Any, SimpleNamespace(frame_store=None)),
        )
    assert raised.value.code == "saved_drawing_unavailable"
    assert key_digest("component", "cmp_legacy") in str(raised.value)
    assert "cmp_legacy" not in str(raised.value)


_COLUMNS = "stat_var, recipient"
"""The title v1 once gave a table that nobody titled."""


@pytest.mark.parametrize(
    ("kind", "typed", "changed", "code"),
    [
        ("table", None, {"title/text": _COLUMNS}, None),
        ("line", None, {"title/text": "country/ETH"}, None),
        ("table", None, {"title/text": _COLUMNS, "columns/0/label": "Donor"}, "labels_differ"),
        ("table", None, {"title/text": None}, "labels_differ"),
        ("key_number", None, {"title/text": "Aid paid"}, "labels_differ"),
        ("table", "Aid by country", {}, None),
        ("table", "Aid by country", {"title/text": _COLUMNS}, "labels_differ"),
    ],
)
def test_a_title_is_compared_when_the_card_has_one_or_it_alone_names_the_measure(
    monkeypatch, kind, typed, changed, code
):
    stream, version = source(("country/ETH", "2023", 1.0), ("country/KEN", "2023", 2.0))
    recipient = "country/ETH" if kind == "key_number" else ["country/ETH", "country/KEN"]
    intent = {"select": {"stat_var": _VAR, "recipient": recipient}}
    title = {"title": typed} if typed else {}
    drawn = draw_chart(stream, version=version, kind=kind, intent=intent | title)
    payload = drawn.at_revision(component_id="comp_" + "0" * 26, revision=1).public()
    saved = cast(dict, payload["resolved_payload"])
    for path, value in changed.items():
        changed_card = _set(saved, f"component/{path}", value)
        assert changed_card != saved
        saved = changed_card
    frame = {"spec_id": version.dataset_id, "content_version": version.version_id}
    member = next(member for member, name in CARD_KINDS.items() if name == kind)
    record = SimpleNamespace(
        component_id="cmp_card",
        revision=1,
        stored_intent={"type": member, "frame_ref": frame, **intent, **title},
        resolved_payload=saved,
    )
    check = mapped_card.LiveCardCheck(cast(Any, None))
    monkeypatch.setattr(
        check, "_open", lambda: SimpleNamespace(frames=None, labels=SimpleNamespace(lookup=_none))
    )
    monkeypatch.setattr(check, "_drawn", lambda *_, **__: payload["resolved_payload"])

    def compared():
        return check(
            cast(Any, record), kind=kind, intent=intent, frame=FrameRef(**frame), version=version
        )

    if code is None:
        assert compared() == frozenset()
        return
    with pytest.raises(MappingDeferred) as deferred:
        compared()
    assert deferred.value.code == code


def _none(refs):
    return {}


_CODE = "stat_var_crsPurpose"


@pytest.mark.parametrize(
    ("kind", "title", "changed", "code"),
    [
        ("line", "Malaria aid", {}, None),
        ("table", "Malaria aid", {}, None),
        ("key_number", "Malaria aid", {}, None),
        ("line", "Aid", {}, "labels_differ"),
        ("line", "Antimalarial aid", {}, "labels_differ"),
        ("line", "Aid", {"codes": ("country/ETH", "country/ETH")}, "labels_differ"),
        ("table", "Aid", {}, "labels_differ"),
        ("line", "Malaria aid", {"live": False}, "labels_differ"),
        ("line", "Malaria aid", {"codes": ("malaria", "health")}, "labels_differ"),
        ("line", "Malaria aid", {"moved": 1.0}, "values_differ"),
        ("line", "Malaria aid", {"fault": "io"}, "frame_unread"),
    ],
)
def test_a_live_card_may_leave_out_a_code_all_its_rows_share_where_it_shows_its_name(
    monkeypatch, kind, title, changed, code
):
    live, moved = changed.get("live", True), changed.get("moved", 0.0)
    codes = changed.get("codes", ("malaria", "malaria"))
    stream, version = source(("country/ETH", "2023", 1.0), ("country/KEN", "2023", 2.0))
    recipient = "country/ETH" if kind == "key_number" else ["country/ETH", "country/KEN"]
    intent = {"select": {"stat_var": _VAR, "recipient": recipient}, "title": title}
    drawn = draw_chart(stream, version=version, kind=kind, intent=intent)
    payload = drawn.at_revision(component_id="comp_" + "0" * 26, revision=1).public()
    stream.seek(0)
    native = chart._read_frame(stream, version=version, datasets=None, enrichment=None)
    columns, rows = native.frame["columns"], cast(list, native.frame["rows"])
    at = cast(list, columns).index("value")
    document = {
        **native.frame,
        "columns": [*cast(list, columns), _CODE],
        "rows": [
            [*(cell + moved if place == at else cell for place, cell in enumerate(row)), named]
            for row, named in zip(rows, codes, strict=True)
        ],
    }
    view = compute_structural_view(frame=document, continuation=None)
    ref = FrameRef("ops_" + "1" * 32, "ocv_" + "1" * 32)
    v1 = replace(native, frame_ref=ref, frame=document, structural_view=view)
    store = cast(Any, SimpleNamespace(load=lambda *, frame_ref: v1))
    member = next(member for member, name in CARD_KINDS.items() if name == kind)
    record = SimpleNamespace(
        component_id="cmp_card",
        revision=1,
        stored_intent={"type": member, "frame_ref": asdict(ref), **intent},
        catalog_version=payload["catalog_version"],
    )
    record.resolved_payload = mapped_card._rendered(cast(Any, record), ref, store)
    if "fault" in changed:

        def unread(*, frame_ref):
            raise FrameUnavailable(reason=changed["fault"], detail="down")

        store.load = unread
    check = mapped_card.LiveCardCheck(cast(Any, None))
    opened = SimpleNamespace(
        frames=SimpleNamespace(frame_store=store), labels=SimpleNamespace(lookup=_none)
    )
    monkeypatch.setattr(check, "_open", lambda: opened)
    monkeypatch.setattr(check, "_drawn", lambda *_, **__: payload["resolved_payload"])

    def compared():
        return check(
            cast(Any, record), kind=kind, intent=intent, frame=ref, version=version, live=live
        )

    if code is None:
        assert "codes_unnamed" in compared()
        return
    with pytest.raises(MappingDeferred) as deferred:
        compared()
    assert deferred.value.code == code
