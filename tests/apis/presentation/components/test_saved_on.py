"""A mapped card on a version that lacks a value it lists: `/v2` draws what v1's own render of
the card draws, and refuses once the version the card was made on cannot be read."""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest

from dfo_apis.presentation.components import chart
from dfo_apis.presentation.components.saved_on import (
    ORIGINAL_VALUES,
    OriginalBusy,
    OriginalUnread,
    SavedOn,
    original_values,
    saved_on,
)
from dfo_apis.presentation.components.selection import SelectionRejected
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.core.errors import AssemblerRefusal
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable, RevisionRecord
from dfo_data_tools.assembler.pipeline.render import render_on_frame
from dfo_data_tools.assembler.testing.fakes import FakeFrameStore
from tests.apis.presentation.components.test_chart import _VAR, source

_ETH, _KEN, _UGA, _TZA = (f"country/{code}" for code in ("ETH", "KEN", "UGA", "TZA"))
_TWO = [_ETH, _KEN]
_MEMBER = {"bar": "bar_chart", "line": "line_chart", "table": "table", "key_number": "stat_card"}


def _on(version_id: str, countries, variables=(_VAR,)):
    """A version with one value a country and year."""
    stream, version = source(
        *(
            (country, year, 10 * place + int(year) - 2000)
            for place, country in enumerate(countries, 1)
            for year in ("2023", "2024")
        ),
        variables=variables,
    )
    return stream, replace(version, version_id="cv_" + version_id * 32)


def _card(made_on, read=None, settled=False):
    """`SavedOn` over a version in memory. `read` replaces its file read."""
    stream, version = made_on
    reads = []

    def file_bytes(asked):
        reads.append(asked.version_id)
        return read() if read is not None else stream.getvalue()

    return SimpleNamespace(
        frame=FrameRef(version.dataset_id, version.version_id),
        datasets=None,
        version=lambda: version,
        file_bytes=file_bytes,
        codes_by_label=lambda frame: {},
        settled=settled,
        reads=reads,
        values=None,
    )


def _made_on_a_calculation(made_on, *, recorded=True):
    """`SavedOn` of a live card made on a v1 calculation of these rows, as its state holds them."""
    stream, version = made_on
    frame = chart._read_frame(stream, version=version, datasets=None, enrichment=None)
    pair = {"spec_id": "ops_" + "1" * 32, "content_version": "ocv_" + "1" * 32}
    state = {
        "legacy_component_id": "cmp_card",
        "legacy_payload": {"provenance": {"inputs": [pair]}},
        ORIGINAL_VALUES: json.loads(json.dumps(original_values(frame))),
    }
    if not recorded:
        del state[ORIGINAL_VALUES]
    card = saved_on(state, datasets=None, open_file=None, code_index=lambda: None)

    def unrecorded():
        raise OriginalUnread(card.frame, "is not recorded")

    return (
        card
        if recorded
        else SimpleNamespace(
            frame=card.frame,
            values=None,
            settled=False,
            version=unrecorded,
            codes_by_label=card.codes_by_label,
        )
    )


class _Expired(FakeFrameStore):
    """V1's frame store, in which each frame it was not given has expired."""

    def load(self, *, frame_ref):
        if frame_ref not in self._frames:
            raise FrameUnavailable(reason="expired", detail="gone")
        return super().load(frame_ref=frame_ref)


def _v1(kind, intent, made_on, shown_on, *, lost=False):
    """V1's render of the card on `shown_on`: its component and warnings, or `None` refused. With
    `lost`, v1 no longer has the frame the card was made on."""
    frames = [
        chart._read_frame(stream, version=version, datasets=None, enrichment=None)
        for stream, version in (made_on, shown_on)
    ]
    release = BakedReleaseRegistry().pinned()
    stored = {
        **intent,
        "type": _MEMBER[kind],
        "frame_ref": {
            "spec_id": frames[0].frame_ref.spec_id,
            "content_version": frames[0].frame_ref.content_version,
        },
    }
    record = RevisionRecord(
        component_id="cmp_card",
        revision=1,
        stored_intent=stored,
        resolved_payload={},
        catalog_version=release.catalog_version,
        schema_version=release.schema_version,
        formatter_profile=release.formatter_profile,
    )
    try:
        minted = render_on_frame(
            record=record,
            target_frame=frames[1].frame_ref,
            frame_store=_Expired(frames={one.frame_ref: one for one in frames[lost:]}),
            release_registry=BakedReleaseRegistry(),
        ).minted
    except AssemblerRefusal:
        return None
    return minted.component, minted.provenance["warnings"]


@pytest.mark.parametrize("kind", ["bar", "line", "table"])
@pytest.mark.parametrize(
    ("had", "listed", "has", "drawn", "reads"),
    [
        pytest.param(_TWO, _TWO, [*_TWO, _UGA], {*_TWO}, 0, id="all-listed-one-joins"),
        pytest.param(_TWO, _TWO, [_ETH, _UGA], {_ETH, _UGA}, 1, id="all-listed-one-leaves"),
        pytest.param(_TWO, _TWO, [_UGA, _TZA], {_UGA, _TZA}, 1, id="all-listed-all-leave"),
        pytest.param([*_TWO, _TZA], _TWO, [_UGA, _ETH], {_ETH}, 1, id="some-listed-one-leaves"),
        pytest.param([*_TWO, _TZA], _TWO, [_UGA, _TZA], None, 1, id="some-listed-all-leave"),
        pytest.param(_TWO, _KEN, [_UGA], {_UGA}, 0, id="one-named-the-only-other"),
        pytest.param(_TWO, _KEN, [_UGA, _TZA], None, 0, id="one-named-two-others"),
    ],
)
def test_a_mapped_card_on_another_version_draws_as_v1_renders_it(
    kind, had, listed, has, drawn, reads
):
    made_on = _on("a", had)
    shown_on = _on("b", has)
    intent = {"select": {"recipient": listed}}
    expected = _v1(kind, intent, made_on, shown_on)
    assert (expected is None) == (drawn is None)
    card = _card(made_on)

    def draw(saved_on=card):
        stream, version = shown_on
        return chart.draw_chart(
            stream,
            version=version,
            kind=kind,
            intent=intent,
            stored_selection=True,
            saved_on=saved_on,
        )

    if expected is None:
        with pytest.raises(SelectionRejected) as refused:
            draw()
        assert refused.value.reason == "value_unmatched"
        assert not isinstance(refused.value, OriginalUnread)
    else:
        reply = draw().at_revision(component_id="comp_" + "3" * 26, revision=1)
        payload = reply.public()["resolved_payload"]
        assert (payload["component"], payload["provenance"]["warnings"]) == expected
        assert {row["recipient"] for row in reply.rows} == drawn
        assert reply.public()["stored_intent"]["select"]["recipient"] == listed
        assert bool(expected[1]) == (reads == 1)
        assert draw(_made_on_a_calculation(made_on)) == draw()
    assert len(card.reads) == reads * (1 if expected is None else 2)


@pytest.mark.parametrize("kind", ["bar", "line", "table"])
@pytest.mark.parametrize(
    ("had", "has", "drawn"),
    [
        pytest.param(_TWO, [_ETH, _UGA], {_ETH}, id="all-listed-one-left"),
        pytest.param([*_TWO, _TZA], [_ETH, _UGA], {_ETH}, id="some-listed-one-left"),
        pytest.param(_TWO, [_UGA, _TZA], None, id="none-left"),
    ],
)
def test_a_card_whose_original_is_gone_draws_where_it_stands_as_v1_renders_it(
    kind, had, has, drawn
):
    made_on, shown_on = _on("a", had), _on("b", has)
    intent = {"select": {"recipient": _TWO}}
    expected = _v1(kind, intent, made_on, shown_on, lost=True)

    def gone():
        raise OriginalUnread(FrameRef(made_on[1].dataset_id, made_on[1].version_id), "is gone")

    def draw(settled, card=None):
        stream, version = shown_on
        return chart.draw_chart(
            stream,
            version=version,
            kind=kind,
            intent=intent,
            stored_selection=True,
            saved_on=card or _card(made_on, read=gone, settled=settled),
        )

    with pytest.raises(OriginalUnread):
        draw(settled=False)
    # A calculation whose values were never recorded.
    calculation = _made_on_a_calculation(made_on, recorded=False)
    if drawn is None:
        assert expected is None
        with pytest.raises(SelectionRejected):
            draw(settled=True)
        return
    assert draw(settled=False, card=calculation) == draw(settled=True)
    reply = draw(settled=True).at_revision(component_id="comp_" + "3" * 26, revision=1)
    payload = reply.public()["resolved_payload"]
    assert (payload["component"], payload["provenance"]["warnings"]) == expected
    assert {row["recipient"] for row in reply.rows} == drawn


@pytest.mark.parametrize("readable", [True, False])
def test_a_page_reads_one_original_once_for_all_its_cards(monkeypatch, readable):
    """24 cards made on one version, on a later one without a listed country."""
    made_on, shown_on = _on("a", _TWO), _on("b", [_ETH, _UGA])
    card = _card(made_on, read=None if readable else lambda: b"not a frame", settled=True)
    decoded = []
    read_frame = chart._read_frame
    monkeypatch.setattr(
        chart,
        "_read_frame",
        lambda stream, **known: (
            decoded.append(known["version"].version_id) or read_frame(stream, **known)
        ),
    )

    def draw():
        stream, version = shown_on
        return chart.draw_chart(
            stream,
            version=version,
            kind="bar",
            intent={"select": {"recipient": _TWO}},
            stored_selection=True,
            saved_on=card,
        )

    alone = draw()
    card.reads.clear()
    decoded.clear()
    with chart.component_draw_scope():
        drawn = [draw() for _ in range(24)]
    assert card.reads == [made_on[1].version_id]
    assert sorted(decoded) == [made_on[1].version_id, shown_on[1].version_id]
    assert all(one == alone for one in drawn)
    assert {row["recipient"] for row in alone.rows} == ({_ETH, _UGA} if readable else {_ETH})


def test_an_edited_card_refuses_a_version_that_lacks_a_listed_country():
    stream, version = _on("b", [_ETH, _UGA])
    with pytest.raises(SelectionRejected) as refused:
        chart.draw_chart(
            stream,
            version=version,
            kind="bar",
            intent={"select": {"recipient": _TWO}},
            stored_selection=True,
        )
    assert refused.value.reason == "value_unmatched"


@pytest.mark.parametrize("held", [[_ETH, _KEN, _UGA], [_ETH, _UGA]])
def test_an_original_that_does_not_decode_refuses_only_a_card_that_needs_it(held):
    card = _card(_on("a", _TWO), read=lambda: b"not a frame")
    stream, version = _on("b", held)

    def draw():
        return chart.draw_chart(
            stream,
            version=version,
            kind="bar",
            intent={"select": {"recipient": _TWO}},
            stored_selection=True,
            saved_on=card,
        )

    if _KEN in held:
        assert {row["recipient"] for row in draw().rows} == {_ETH, _KEN}
        return
    with pytest.raises(OriginalUnread) as refused:
        draw()
    assert refused.value.reason == "value_unmatched"
    assert card.frame.content_version in refused.value.detail


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (ObjectMissing(bucket="pinned", object_name="a"), OriginalUnread),
        # A dropped connection is an `OSError`, as the error of a file that does not decode is.
        (ConnectionError("reset"), OriginalBusy),
        (MemoryError(), MemoryError),
    ],
)
@pytest.mark.parametrize("settled", [False, True])
def test_a_store_that_does_not_answer_is_no_lost_file(raised, expected, settled):
    made_on = _on("a", _TWO)

    def open_file(tier, name, size):
        assert size == made_on[1].files["parquet"].bytes
        raise raised

    frame = FrameRef(made_on[1].dataset_id, made_on[1].version_id)
    real = SavedOn(frame, SimpleNamespace(), open_file, lambda: None)
    card = _card(made_on, read=lambda: real.file_bytes(made_on[1]), settled=settled)
    stream, version = _on("b", [_ETH, _UGA])
    lost = settled and expected is OriginalUnread
    with nullcontext() if lost else pytest.raises(expected):
        chart.draw_chart(
            stream,
            version=version,
            kind="bar",
            intent={"select": {"recipient": _TWO}},
            stored_selection=True,
            saved_on=card,
        )


@pytest.mark.parametrize(
    ("named", "variables", "mapped", "native"),
    [
        pytest.param({}, (_VAR,), False, True, id="one-unnamed"),
        pytest.param({"stat_var": _VAR}, (_VAR,), True, True, id="one-named"),
        pytest.param({}, (_VAR, "dcid:Count_Household"), True, True, id="two-unnamed"),
    ],
)
def test_a_mapped_table_has_the_columns_of_v1_and_a_native_one_names_its_only_variable(
    named, variables, mapped, native
):
    made_on = _on("a", _TWO, variables)
    intent = {"select": {"recipient": _TWO, **named}}
    component, _ = _v1("table", intent, made_on, made_on)

    def draw(saved_on):
        stream, version = made_on
        stream.seek(0)
        drawing = chart.draw_chart(
            stream,
            version=version,
            kind="table",
            intent=intent,
            stored_selection=True,
            saved_on=saved_on,
        )
        public = drawing.at_revision(component_id="comp_" + "3" * 26, revision=1).public()
        return public["resolved_payload"]["component"]

    def names_variable(drawn):
        return "stat_var" in {column["key"] for column in drawn["columns"]}

    card = draw(_card(made_on))
    assert card == component
    assert (names_variable(card), names_variable(draw(None))) == (mapped, native)
