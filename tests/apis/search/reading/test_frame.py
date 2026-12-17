"""The frame each door builds for one part (`dfo_apis.search.reading.frame`).

The two text doors ask the place-set world (`_place_set_world`) one selection each; the
event tests ask the fixture CRS index for "aid flows to Kenya".
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import pytest

from dfo_apis.search.models.doors.request import (
    Operation,
    ParsedEntity,
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.reading.frame import Frame, door_frame, with_recall
from dfo_apis.search.reading.matches.quantity import quantity_requirement
from dfo_apis.search.reading.model_reads.extract import Extraction
from dfo_apis.search.reading.model_reads.extracted import ExtractedEntity
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.core import resolve_events
from search.engine.events import FrameEvent, InterpretationEvent, ShapeEvent, serialize_sse
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._place_set_world import (
    AID,
    WHO,
    Doors,
    destination,
    members,
    origin,
)
from tests.apis.search.test_operations_e2e import OpenFlowAndSectorBindLLM
from tests.apis.search.test_qualifier_suppression_and_provenance import e2e_graph_for

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_VARIABLE = "aid flows"
_EMPTY_SDMX = FakeSdmxClient(observations={}, availability={})


def _llm() -> OpenFlowAndSectorBindLLM:
    return OpenFlowAndSectorBindLLM(
        Extraction(
            kind="resolution",
            variables=[_VARIABLE],
            entities=[ExtractedEntity(text="Kenya", span="Kenya", role="recipient", cue="to")],
        )
    )


def _events(request: ResolveRequest) -> list[Any]:
    async def collect() -> list[Any]:
        return [
            event
            async for event in resolve_events(
                request, graph=e2e_graph_for(_VARIABLE), llm=_llm(), sdmx=_EMPTY_SDMX
            )
        ]

    return asyncio.run(collect())


def _without_stated_by(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_stated_by(v) for k, v in value.items() if k != "stated_by"}
    if isinstance(value, list):
        return [_without_stated_by(item) for item in value]
    return value


@pytest.fixture
def doors(monkeypatch: pytest.MonkeyPatch) -> Doors:
    return Doors(monkeypatch)


@contextmanager
def _built_frames() -> Iterator[list[Frame]]:
    """Every frame the text doors complete after recall, in the order they are built."""
    frames: list[Frame] = []

    def recalled(*args: Any, **kwargs: Any) -> Frame:
        frames.append(with_recall(*args, **kwargs))
        return frames[-1]

    with patch("search.engine.region.phase_rank_bind.with_recall", recalled):
        yield frames


_FLOW = (
    "aid from France to Kenya",
    AID,
    (
        ExtractedEntity(text="France", span="France", role="source", cue="from"),
        ExtractedEntity(text="Kenya", span="Kenya", role="recipient", cue="to"),
    ),
    (origin("France"), destination("Kenya")),
)
_MEMBERS = (
    "how much do African countries spend on their own health care?",
    WHO,
    (ExtractedEntity(text="Africa", span="African", members=True),),
    (members("Africa"),),
)


@pytest.mark.parametrize(
    ("query", "stat_var", "extracted", "posted"), [_FLOW, _MEMBERS], ids=["flow", "members"]
)
def test_one_selection_gives_one_frame_through_both_text_doors(
    doors: Doors,
    query: str,
    stat_var: str,
    extracted: tuple[ExtractedEntity, ...],
    posted: tuple[ParsedEntity, ...],
):
    """A selection asked through raw_text and its parsed form builds one frame after
    recall. Extraction states the raw_text door's fields and the caller the parsed door's."""
    with _built_frames() as frames:
        doors.raw_text(query, stat_var, *extracted)
        doors.first_answer(stat_var, *posted)
    raw, parsed = frames

    assert _without_stated_by(raw.model_dump(mode="json")) == _without_stated_by(
        parsed.model_dump(mode="json")
    )
    assert all(place.dcids for place in raw.places)
    assert [frame.variable.stated_by for frame in frames] == ["extraction", "caller"]
    assert [{p.stated_by for p in frame.places} for frame in frames] == [
        {"extraction"},
        {"caller"},
    ]


def test_the_frame_event_follows_the_interpretation_and_precedes_the_shape():
    """The interpretation fires once for the request at entry, and each part's completed
    frame fires after its recall, before its shape."""
    events = _events(
        ResolveRequest(
            input=RawTextInput(query="aid flows to Kenya"), response_options=ResolveOptions()
        )
    )
    kinds = [
        event.kind
        for event in events
        if isinstance(event, InterpretationEvent | FrameEvent | ShapeEvent)
    ]
    assert kinds == ["interpretation", "frame", "shape"]
    (frame_event,) = [event for event in events if isinstance(event, FrameEvent)]
    sent = json.loads(serialize_sse(frame_event).split("data: ", 1)[1])
    assert sent["variable_index"] == 0
    assert sent["frame"]["variable"] == {"value": _VARIABLE, "stated_by": "extraction"}
    assert sent["frame"]["normalisation"]["form"] == {"value": ["level"], "stated_by": "default"}


def _completed(variable: str, *, date_request: DateRequest | None = None) -> Frame:
    frame = door_frame(
        door="parsed",
        variable=variable,
        entities=[],
        entity_roles={},
        member_entities=frozenset(),
        pins={},
        date_request=date_request,
        unit_text=None,
        scope=None,
        operations=(),
        open_axes=frozenset(),
    )
    return with_recall(
        frame,
        dropped_phrases=(),
        matches={},
        ties=(),
        readings=(),
        requirement=quantity_requirement([variable]),
        measure_class=None,
        place_sets={},
        role_bearing=False,
        slot_defaults=(),
    )


@pytest.mark.parametrize(
    ("variable", "date_request", "stat_type", "form", "window"),
    [
        ("GDP", None, ("measuredValue", "default"), (("level",), "default"), ("all", "default")),
        (
            "GDP growth",
            DateRequest(window=None, latest=True),
            ("growthRate", "reader"),
            (("level",), "default"),
            ("latest", "caller"),
        ),
        (
            "GDP per capita",
            DateRequest(window=TimeWindow(start_year=2010, end_year=2020), latest=False),
            ("measuredValue", "default"),
            (("per_person",), "reader"),
            (TimeWindow(start_year=2010, end_year=2020), "caller"),
        ),
    ],
    ids=["all-defaults", "growth-latest", "per-capita-window"],
)
def test_a_field_the_question_leaves_unstated_carries_its_default(
    variable, date_request, stat_type, form, window
):
    """The statType is measuredValue unless a measure word states another, the form a
    level unless the words name one, and the window every year unless one is named."""
    frame = _completed(variable, date_request=date_request)
    assert frame.measure is not None
    assert frame.normalisation is not None
    assert (frame.measure.stat_type.value, frame.measure.stat_type.stated_by) == stat_type
    assert (frame.normalisation.form.value, frame.normalisation.form.stated_by) == form
    assert (frame.window.value, frame.window.stated_by) == window
    assert frame.window_defaulted == (window[1] == "default")
    assert (frame.price_basis.value, frame.price_basis.stated_by) == (None, "default")


@pytest.mark.parametrize(
    ("operations", "open_axes", "stated_by"),
    [
        ((), frozenset(), {"raw_text": "default", "parsed": "default"}),
        (
            (Operation(verb="rank", phrase="top 5 donors", over="origin"),),
            frozenset({"origin"}),
            {"raw_text": "extraction", "parsed": "caller"},
        ),
    ],
    ids=["none", "rank"],
)
def test_operations_and_open_roles_name_who_stated_them_only_when_asked(
    operations, open_axes, stated_by
):
    """A part that asks for no operation and no open role states none, whichever door it
    came through; one that asks for them states them by its door's reader."""
    for door in ("raw_text", "parsed"):
        frame = door_frame(
            door=door,
            variable="aid",
            entities=[],
            entity_roles={},
            member_entities=frozenset(),
            pins={},
            date_request=None,
            unit_text=None,
            scope=None,
            operations=operations,
            open_axes=open_axes,
        )
        assert (frame.operations.stated_by, frame.open_roles.stated_by) == (stated_by[door],) * 2


def test_the_stat_type_words_are_the_code_index_s_declaration(monkeypatch):
    """The frame reads the words that state a statType from the code index
    (`CodeIndex.stat_type_words`): an index declaring none leaves "GDP growth" at the
    default."""
    monkeypatch.setattr(get_index(), "stat_type_words", ())
    frame = _completed("GDP growth", date_request=None)
    assert frame.measure is not None
    assert (frame.measure.stat_type.value, frame.measure.stat_type.stated_by) == (
        "measuredValue",
        "default",
    )
