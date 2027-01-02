"""A purpose the question names is pinned on every reading whose slots include the purpose."""

from __future__ import annotations

import pytest

from dfo_apis.search.binding.bind import _UniversalBindOutput
from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.models.response import DefinitePart, NoDataPart, Resolution
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.reading.frame import Frame, with_recall
from dfo_apis.search.runtime.clients.parser_contract import Target
from search.engine.events import Event, ResponseEvent
from search.engine.region import phase_rank_bind
from tests.apis.search.support._binders import ReplyBinder, elected_reply
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import make_request, offline_events
from tests.apis.search.support._reading import entity, target
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_log_coverage",
)


_KEN = "country/KEN"
_VARIABLE = "education widgets"


@pytest.fixture
def _log_coverage(search_settings):
    """ "widgets" beside education is a word no coverage reader covers, so log mode keeps these cases
    answering.
    """
    search_settings(qualifier_coverage="log")


_AMOUNT = "Amount_Widget"
_COUNT = "Count_Widget"
_HEALTH = "CRSPurposeCode12110"
_EDUCATION = "CRSPurposeCode11110"


def _arcs(sv: str, measured_property: str, purpose: str) -> dict:
    return {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": sv}]},
        "populationType": {"nodes": [{"dcid": "Widget"}]},
        "measuredProperty": {"nodes": [{"dcid": measured_property}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "constraintProperties": {"nodes": [{"dcid": "crsPurpose"}]},
        "crsPurpose": {"nodes": [{"dcid": purpose}]},
    }


class _LLM:
    def __init__(self, also_plausible: list[int] | None, *, nearest: bool = False) -> None:
        self._also_plausible = also_plausible
        self._nearest = nearest

    async def generate_structured(self, *, prompt, system, schema):
        if schema is Target:
            return Target.model_validate(
                target(measures=[_VARIABLE], entities=[entity("Kenya")])
            ), None
        if self._nearest and "NOT ELECTABLE" in prompt:
            return _UniversalBindOutput(
                chosen_shape_index=0, ask="no reading holds the purpose", nearest_refused_index=0
            ), None
        return elected_reply(0, also_plausible=self._also_plausible), None


def _events(
    members: dict[str, tuple[str, str]],
    *,
    also_plausible=None,
    without_data=frozenset(),
    nearest: bool = False,
    binder: Binder | None = None,
) -> list[Event]:
    graph = FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            "crsPurpose": {"label": "purpose"},
            _HEALTH: {"label": "Health policy"},
            _EDUCATION: {"label": "Education policy"},
            **{
                sv: {"label": sv, "type": "StatisticalVariable", "arcs": _arcs(sv, *facts)}
                for sv, facts in members.items()
            },
        },
        detect={
            _VARIABLE: {
                "svs": list(members),
                "cosine_scores": [0.9 - 0.01 * rank for rank in range(len(members))],
            }
        },
        resolve={"Kenya": _KEN},
        obs={
            f"{sv}|{_KEN}": [
                {
                    "earliestDate": "2020",
                    "latestDate": "2021",
                    "obsCount": 2,
                    "provenanceId": "dc/base/WidgetFixture",
                }
            ]
            for sv in members
            if sv not in without_data
        },
    )
    return offline_events(
        make_request(f"{_VARIABLE} in Kenya"),
        graph=graph,
        llm=_LLM(also_plausible, nearest=nearest),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        binder=binder,
    )


def _resolve(members: dict[str, tuple[str, str]], **kwargs) -> Resolution:
    (response,) = [e.response for e in _events(members, **kwargs) if isinstance(e, ResponseEvent)]
    assert isinstance(response, Resolution)
    return response


def _purpose(spec: Spec) -> tuple[list[tuple[str, str | None]], str, str]:
    (slot,) = (s for s in spec.resolved.slots if s.key.property is not None)
    (identity_slot,) = spec.definition.identity.slots
    return (
        [(q.disposition, q.slot) for q in spec.resolved.trace.query_qualifiers],
        slot.binding.kind,
        identity_slot.binding.state,
    )


def test_a_reading_holding_no_member_of_the_named_purpose_refuses_before_bind(monkeypatch):
    frames: list[Frame] = []

    def recalled(*args, **kwargs) -> Frame:
        frames.append(with_recall(*args, **kwargs))
        return frames[-1]

    monkeypatch.setattr(phase_rank_bind, "with_recall", recalled)
    response = _resolve({_AMOUNT: ("amount", _HEALTH)})
    (frame,) = frames

    assert [(c.vocabulary, c.codes) for c in frame.measure.codes.value] == [
        (("crsPurpose",), ("CRSPurposeCode110",))
    ]
    (part,) = response.parts
    assert isinstance(part, NoDataPart)
    assert part.no_data.reason == "qualifier_not_bound"
    assert [(q.text, q.slot) for q in part.no_data.unbound_qualifiers] == [
        ("education", "crsPurpose")
    ]
    assert part.no_data.flagged_match is None
    assert part.departures == []
    assert "query_qualifier_dropped" not in [w.code for w in part.warnings]


def test_a_refused_reading_bind_names_as_nearest_is_flagged_and_refused_on_its_trace():
    response = _resolve({_AMOUNT: ("amount", _HEALTH)}, nearest=True)

    (part,) = response.parts
    assert isinstance(part, NoDataPart)
    assert part.no_data.reason == "qualifier_not_bound"
    flagged = part.no_data.flagged_match
    assert flagged is not None
    refused = [(q.text, q.slot) for q in part.no_data.unbound_qualifiers]
    assert refused == [("education", "crsPurpose")]
    assert [(q.text, q.slot) for q in flagged.resolved.trace.query_qualifiers] == refused
    assert part.departures == []
    assert "query_qualifier_dropped" not in [w.code for w in part.warnings]


def test_a_definite_answer_whose_purpose_filter_held_keeps_the_bound_qualifier():
    response = _resolve({_AMOUNT: ("amount", _EDUCATION)})

    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    assert _purpose(part.spec) == ([("bound", "crsPurpose")], "value", "value")


def test_the_reading_holding_the_named_purpose_answers_beside_one_that_holds_none():
    response = _resolve({_AMOUNT: ("amount", _HEALTH), _COUNT: ("count", _EDUCATION)})

    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    assert [sv.ref.ref for sv in part.spec.resolved.members] == [_COUNT]
    assert _purpose(part.spec) == ([("bound", "crsPurpose")], "value", "value")
    assert "query_qualifier_dropped" not in [w.code for w in part.warnings]


def test_a_measure_sibling_whose_purpose_filter_held_rides_on_the_refusal():
    """The count sibling is no equivalent or price-basis sibling of the amount (status rule 1)."""
    response = _resolve(
        {_AMOUNT: ("amount", _EDUCATION), _COUNT: ("count", _EDUCATION)},
        also_plausible=[1],
        without_data={_AMOUNT},
        binder=ReplyBinder(),
    )

    (part,) = response.parts
    assert isinstance(part, NoDataPart)
    assert part.no_data.gate == "only_alternate_has_data"
    alternate = part.no_data.alternate_match
    assert alternate is not None
    assert [sv.ref.ref for sv in alternate.resolved.members] == [_COUNT]
    assert _purpose(alternate)[1:] == ("value", "value")
