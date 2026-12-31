"""End-to-end tests for operations on the raw-text and parsed doors, and for the
options and slot token an entity_ambiguous part carries.

An operation rides on the part it names, and its phrase reaches that part's bind the way
a dropped qualifier's does, with no query_qualifier_dropped warning and no sentence note.
On the raw-text door a ranked party qualifier ("top 5 donors") reads as a rank over that
side, and a year after the current one as a forecast. The fixture is the fixture CRS
index with the query "standard grants", which leaves crsTypeOfFlow open for the binder.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import pytest
from dfo_spec_kit.registry import load_registry

from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED, SLOT_DEFAULTED
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    Operation,
    ParsedDate,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityEntry,
    ResubmitParsedEntry,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    NoDataPart,
)
from dfo_apis.search.runtime.clients.parser_contract import Target
from search.engine.core import resolve_events
from search.engine.entry.operations import with_forecast
from search.engine.entry.parsed import interpret_parts
from search.engine.events import ResponseEvent, SentenceEvent
from tests.apis.search.binding.test_bind import (
    RESOLVE_DETECT_QUERY,
    RESOLVE_NODES,
    RESOLVE_RESOLVE,
    RESOLVE_SV,
)
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import make_request, offline_resolve
from tests.apis.search.support._reading import date, entity, reader_of, target
from tests.apis.search.test_declared_default_e2e import filter_for
from tests.apis.search.test_qualifier_suppression_and_provenance import (
    E2E_KEN_DCID,
    E2E_NODES,
    E2E_OBS,
    E2E_SV_DCID,
    e2e_graph_for,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


QUERY = "standard grants"
EMPTY_SDMX = FakeSdmxClient(observations={}, availability={})


class ScriptedLLM:
    """Answer a scripted reading (a `Target`), record every bind prompt by variable, and
    claim `requested_all_phrase` on crsTypeOfFlow when one is given."""

    def __init__(self, reading: dict, *, requested_all_phrase: str | None = None):
        self._reading = reading
        self._phrase = requested_all_phrase
        self.bind_prompts: dict[str, str] = {}

    async def generate_structured(self, *, prompt, system, schema):
        if schema is Target:
            return Target.model_validate(self._reading), None
        assert schema.__name__ == "_UniversalBindOutput"
        variable = next(
            line.removeprefix("Variable phrase: ")
            for line in prompt.splitlines()
            if line.startswith("Variable phrase: ")
        )
        self.bind_prompts[variable] = prompt
        bindings = []
        if self._phrase is not None and variable == QUERY:
            bindings.append(
                SlotBindingDraft(
                    axis="how",
                    property_dcid="crsTypeOfFlow",
                    kind="unbound",
                    value_dcids=[],
                    evidence="requested_all",
                    requested_all_phrase=self._phrase,
                )
            )
        return elected_reply(0, bindings=bindings, also_plausible=[]), None


# The query a reader read the parts of `interpret_parts` from (`ReaderContext.query`).
_READER_QUERY = "standard grants in Kenya in 2050"


def reading(
    *measures: str,
    entities: Sequence[str | dict] = ("Kenya",),
    qualifiers: Sequence[str] = (),
    dates: Sequence[dict] = (),
) -> dict:
    """The reading of `measures` (`QUERY` alone by default) at `entities`, the first
    measure with `qualifiers`."""
    named = measures or (QUERY,)
    parts = [{"measure": named[0], "qualifiers": list(qualifiers)}, *named[1:]]
    return target(measures=parts, entities=entities, dates=list(dates))


def _query_qualifier_warnings(response) -> list[str]:
    return [
        w.message
        for w in [*response.diagnostics.warnings, *(w for p in response.parts for w in p.warnings)]
        if w.code == QUERY_QUALIFIER_DROPPED
    ]


def _givers_noted(part) -> list[str | None]:
    return [d.asked for d in part.departures if d.code == "breakdown_not_applied"]


def _measures_not_applied(part) -> list[str | None]:
    """What each `measure_not_applied` departure on `part` says the request asked."""
    return [d.asked for d in part.departures if d.code == "measure_not_applied"]


# The fixture's member measures grant equivalents, which count ODA as CRS flows 10 and 60
# (`dfo_data_tools.indexes.code_index.model.scope_conventions.BASIS_MEASURES`), so the ODA default binds both.
_GE_ODA_FLOWS = ["CRSTypeOfFlow10", "CRSTypeOfFlow60"]
_ODA_DEFAULT_NOTE = (
    "No flow was named, so the answer covers official development assistance, the default flow."
)


def _slot_defaulted_warnings(response) -> list[str]:
    return [
        w.message
        for w in [*response.diagnostics.warnings, *(w for p in response.parts for w in p.warnings)]
        if w.code == SLOT_DEFAULTED
    ]


def test_a_rank_operation_rides_on_its_part_with_the_donor_axis_open():
    """'top 5 donors for standard grants' carries rank over origin, binds no donor, and notes
    that the data does not mark them, with nothing said of the phrase itself."""
    llm = ScriptedLLM(reading(qualifiers=["top 5 donors"]))
    response = offline_resolve(
        make_request("top 5 donors for standard grants in Kenya"),
        graph=e2e_graph_for(QUERY),
        llm=llm,
        sdmx=EMPTY_SDMX,
    )

    rank = Operation(verb="rank", phrase="top 5 donors", over="origin")
    part = response.parts[0]
    assert part.status == "definite"
    assert part.operations == [rank]
    assert part.restatement is not None
    assert part.restatement.qualifiers == ["top 5 donors"]
    assert not any(e.role == "origin" for e in part.spec.resolved.entities)
    assert _measures_not_applied(part) == []
    assert _givers_noted(part) == ["donors"]
    assert "was not applied" not in (part.spec.resolved.rendered_sentence or "")
    assert "was not applied" not in (response.rendered_sentence or "")
    assert "  top 5 donors" in llm.bind_prompts[QUERY]


def test_the_recorded_top_5_donors_reading_carries_its_rank_with_no_warning():
    """The recorded reading of the design's headline query posts "top 5 donors" as a
    qualifier of "education aid", which the door reads as a rank over origin; the rank and
    the measure account for every word of it, so the answer carries the rank and no
    unapplied-qualifier warning."""
    response = offline_resolve(make_request("Top 5 donors for education aid"))

    assert [p.operations for p in response.parts] == [
        [Operation(verb="rank", phrase="top 5 donors", over="origin")]
    ]
    assert _query_qualifier_warnings(response) == []
    assert "was not applied" not in (response.rendered_sentence or "")


class OpenFlowAndSectorBindLLM(ScriptedLLM):
    """Bind leaves crsTypeOfFlow and crsPurpose open and claims no phrase for either."""

    async def generate_structured(self, *, prompt, system, schema):
        result, usage = await super().generate_structured(
            prompt=prompt, system=system, schema=schema
        )
        if schema.__name__ == "_UniversalBindOutput":
            result.bindings = [
                SlotBindingDraft(axis="how", property_dcid=prop, kind="unbound")
                for prop in ("crsTypeOfFlow", "crsPurpose")
            ]
        return result, usage


_SECTORS_QUERY = "Which sectors got the most aid in Kenya in 2022?"


def _read_sector_rank(
    qualifier: str, breakdowns: Sequence[str] = ()
) -> tuple[ResolveRequest, dict]:
    """The raw_text request for `_SECTORS_QUERY` and a reading of "aid" at Kenya with the
    rank `qualifier` and `breakdowns`."""
    part = {"measure": "aid", "qualifiers": [qualifier], "breakdowns": list(breakdowns)}
    return make_request(_SECTORS_QUERY), target(
        measures=[part], entities=[entity("Kenya", "destination")]
    )


@pytest.mark.parametrize(
    ("read", "phrase", "breakdowns"),
    [
        pytest.param(False, "Which sectors got the most", (), id="posted-naming-the-sector"),
        pytest.param(False, "Which got the most", (), id="posted-naming-no-slot"),
        pytest.param(True, "Which sectors got the most", (), id="read-naming-the-sector"),
        pytest.param(True, "most", ("sector",), id="read-beside-a-breakdown"),
    ],
)
def test_a_rank_over_sectors_of_aid_keeps_the_oda_default_and_the_sector_slot_open(
    read, phrase, breakdowns
):
    """The readings of "Which sectors got the most aid in Kenya in 2022?" as a rank over
    category, posted by a client or read from a reader's qualifier
    (`operations.read_operations`): the phrase names the sector slot or no slot, never the
    flow slot, so "aid" still defaults the flow to ODA and the sector slot stays open for
    the rank."""
    request, target_reading = (
        _read_sector_rank(phrase, breakdowns)
        if read
        else (_posted_rank(_SECTORS_QUERY, "aid", phrase), reading("aid"))
    )
    response = offline_resolve(
        request,
        graph=e2e_graph_for("aid"),
        llm=OpenFlowAndSectorBindLLM(target_reading),
        sdmx=EMPTY_SDMX,
    )

    part = response.parts[0]
    assert part.status == "definite"
    assert part.operations == [Operation(verb="rank", phrase=phrase, over="category")]
    flow_filter = filter_for(part.spec, "crsTypeOfFlow")
    assert flow_filter.binding_kind == "set"
    assert [ref.ref for ref in flow_filter.refs] == _GE_ODA_FLOWS
    assert flow_filter.provenance == "declared_default"
    sector_filter = filter_for(part.spec, "crsPurpose")
    assert sector_filter.binding_kind == "unbound"
    assert sector_filter.refs == []
    assert _slot_defaulted_warnings(response) == []


def _graph_through_2022(variable: str) -> FakeGraph:
    """The fixture graph with the flow's points running to 2022, so a query naming 2022
    reads one there (`plan_series.has_points`)."""
    return FakeGraph(
        nodes=E2E_NODES,
        detect={variable: {"svs": [E2E_SV_DCID], "cosine_scores": [0.9]}},
        resolve={"Kenya": E2E_KEN_DCID},
        obs={
            f"{E2E_SV_DCID}|{E2E_KEN_DCID}": [
                {"earliestDate": "2020", "latestDate": "2022", "obsCount": 3}
            ]
        },
    )


@pytest.mark.parametrize(
    ("query", "variable", "phrase", "qualifiers", "qualifier_warnings", "departs"),
    [
        # "most" is operation wording: the phrase keeps its warning and departs not at all.
        (
            "Which flows got the most aid in Kenya in 2022?",
            "aid",
            "Which got the most",
            ["flows got the most aid"],
            ['The requested qualifier "flows got the most aid" was not applied.'],
            [],
        ),
        ("top 5 flows of aid to Kenya", "aid", "top 5", ["flows"], [], []),
        (
            "top 5 sectors by aid flows in Kenya",
            "aid",
            "top 5 sectors by aid flows",
            ["sectors by aid flows"],
            ['The requested qualifier "sectors by aid flows" was not applied.'],
            ["sectors by aid flows"],
        ),
        ("top 5 aid flows to Kenya", "aid flows", "top 5", [], [], []),
        ("top 5 flows of aid to Kenya", "flows of aid", "top 5", [], [], []),
        (
            "Which aid flows to Kenya were largest in 2022?",
            "aid flows",
            "Which were largest",
            [],
            [],
            [],
        ),
    ],
)
def test_a_rank_whose_phrase_opens_no_flow_slot_states_the_oda_default(
    query, variable, phrase, qualifiers, qualifier_warnings, departs
):
    """A rank over flows whose phrase names no slot, or two, opens nothing, and bind
    claims nothing, so "aid" defaults the flow to ODA. The query names the flow slot, so
    the part warns slot_defaulted, and the sentence does not repeat it. A qualifier that
    asked for no more than the flow ("flows") loses its warning to that default; one that
    asked for more keeps it, and departs unless it is operation wording ("flows got the
    most aid"). A part posting no qualifier beside a measure naming flows ("aid flows")
    still warns the default."""
    response = offline_resolve(
        _posted_rank(
            query,
            variable,
            phrase,
            qualifiers=qualifiers,
            time_text="2022" if "2022" in query else None,
        ),
        graph=_graph_through_2022(variable),
        llm=OpenFlowAndSectorBindLLM(reading(variable)),
        sdmx=EMPTY_SDMX,
    )

    part = response.parts[0]
    flow_filter = filter_for(part.spec, "crsTypeOfFlow")
    assert [ref.ref for ref in flow_filter.refs] == _GE_ODA_FLOWS
    assert flow_filter.provenance == "declared_default"
    assert filter_for(part.spec, "crsPurpose").binding_kind == "unbound"
    assert _slot_defaulted_warnings(response) == [_ODA_DEFAULT_NOTE]
    assert _query_qualifier_warnings(response) == qualifier_warnings
    sentence = part.spec.resolved.rendered_sentence or ""
    assert _ODA_DEFAULT_NOTE not in sentence
    assert "was not applied" not in sentence
    assert _measures_not_applied(part) == departs


_NORWAY_DCID = "country/NOR"


@pytest.mark.parametrize(
    ("query", "scripted", "slot_warnings"),
    [
        (
            "aid flows between Norway and Kenya",
            reading("aid flows", entities=["Norway", "Kenya"]),
            [_ODA_DEFAULT_NOTE],
        ),
        (
            "aid flows to Kenya",
            reading("aid", qualifiers=["flows"]),
            [_ODA_DEFAULT_NOTE],
        ),
        (
            "aid flows to Kenya",
            reading("aid"),
            [_ODA_DEFAULT_NOTE],
        ),
        (
            "aid to Kenya",
            reading("aid"),
            [],
        ),
    ],
    ids=["recorded-aid-flows", "flows-dropped", "flows-in-query-only", "aid-to-kenya"],
)
def test_a_flow_default_warns_only_where_the_query_names_flows(query, scripted, slot_warnings):
    """With no operation and bind claiming nothing, "aid" defaults the flow to ODA. The
    part warns slot_defaulted when the variable, a dropped qualifier or the query names
    the flow: the reading of "aid flows between Norway and Kenya" carries "aid flows" as
    its measure. A dropped "flows" warns through slot_defaulted alone,
    with no unapplied-qualifier note. "aid to Kenya" names no flow and does not warn."""
    graph = FakeGraph(
        nodes={**E2E_NODES, _NORWAY_DCID: {"label": "Norway", "type": "Country"}},
        detect={scripted["parts"][0]["measure"]: {"svs": [E2E_SV_DCID], "cosine_scores": [0.9]}},
        resolve={"Kenya": E2E_KEN_DCID, "Norway": _NORWAY_DCID},
        obs=E2E_OBS,
    )
    response = offline_resolve(
        make_request(query),
        graph=graph,
        llm=OpenFlowAndSectorBindLLM(scripted),
        sdmx=EMPTY_SDMX,
    )

    part = response.parts[0]
    flow_filter = filter_for(part.spec, "crsTypeOfFlow")
    assert [ref.ref for ref in flow_filter.refs] == _GE_ODA_FLOWS
    assert flow_filter.provenance == "declared_default"
    assert _slot_defaulted_warnings(response) == slot_warnings
    assert _query_qualifier_warnings(response) == []
    sentence = part.spec.resolved.rendered_sentence or ""
    assert _ODA_DEFAULT_NOTE not in sentence
    assert "was not applied" not in sentence


# The fixture's measure noun is "Test grant equivalent flow", so "by flow" and "per flow"
# read as stated by the heading and write no departure; "across flows" does not.
@pytest.mark.parametrize(
    ("dropped", "departs"),
    [("by flow", []), ("per flow", []), ("across flows", ["across flows"])],
)
def test_a_flow_breakdown_keeps_its_warning_beside_the_default(dropped, departs):
    """A dropped breakdown phrase ("by flow") asked for every flow, and the answer gave
    ODA alone, so the part keeps the phrase's query_qualifier_dropped warning beside
    slot_defaulted, and its measure_not_applied departure unless the heading states
    every word of it."""
    response = offline_resolve(
        make_request(f"aid to Kenya {dropped}"),
        graph=e2e_graph_for("aid"),
        llm=OpenFlowAndSectorBindLLM(reading("aid", qualifiers=[dropped])),
        sdmx=EMPTY_SDMX,
    )

    part = response.parts[0]
    flow_filter = filter_for(part.spec, "crsTypeOfFlow")
    assert [ref.ref for ref in flow_filter.refs] == _GE_ODA_FLOWS
    assert flow_filter.provenance == "declared_default"
    note = f'The requested qualifier "{dropped}" was not applied.'
    assert _slot_defaulted_warnings(response) == [_ODA_DEFAULT_NOTE]
    assert _query_qualifier_warnings(response) == [note]
    assert note not in (part.spec.resolved.rendered_sentence or "")
    assert _measures_not_applied(part) == departs


def test_the_final_sentence_event_states_no_slot_default():
    """slot_defaulted is the election's warning: the part carries it, and neither the final
    sentence event nor the response's sentence, whose plans match, repeats it."""

    async def collect():
        return [
            event
            async for event in resolve_events(
                ResolveRequest(
                    input=RawTextInput(query="aid flows to Kenya"),
                    response_options=ResolveOptions(),
                ),
                identity_version="spec1",
                graph=e2e_graph_for("aid flows"),
                llm=OpenFlowAndSectorBindLLM(reading("aid flows")),
                sdmx=EMPTY_SDMX,
            )
        ]

    events = asyncio.run(collect())
    response = next(event.response for event in events if isinstance(event, ResponseEvent))
    part = response.parts[0]
    assert isinstance(part, DefinitePart)
    final_plan = [event for event in events if isinstance(event, SentenceEvent)][-1].sentence_plan
    assert _slot_defaulted_warnings(response) == [_ODA_DEFAULT_NOTE]
    assert f" {_ODA_DEFAULT_NOTE}" not in [token.text for token in final_plan]
    assert final_plan == part.spec.resolved.sentence_plan


def test_a_first_answer_warns_slot_defaulted_and_its_resubmit_does_not():
    """The first answer's election defaults the flow the query names and warns. The
    resubmit posts the Spec's identity and member, which carry the default, so it elects
    nothing and warns nothing."""
    graph = e2e_graph_for("aid flows")
    first = offline_resolve(
        ResolveRequest(
            input=RawTextInput(query="aid flows to Kenya"),
            response_options=ResolveOptions(),
        ),
        graph=graph,
        llm=OpenFlowAndSectorBindLLM(reading("aid flows")),
        sdmx=EMPTY_SDMX,
    )
    part = first.parts[0]
    assert isinstance(part, DefinitePart)
    assert _slot_defaulted_warnings(first) == [_ODA_DEFAULT_NOTE]

    spec = part.spec
    again = offline_resolve(
        ResolveRequest(
            input=DatasetResubmitInput(
                entries=[
                    ResubmitIdentityEntry(
                        variable_text="aid flows",
                        identity=spec.definition.identity,
                    )
                ]
            ),
            response_options=ResolveOptions(),
        ),
        graph=graph,
        llm=OpenFlowAndSectorBindLLM(reading()),
        sdmx=EMPTY_SDMX,
    )
    assert isinstance(again.parts[0], DefinitePart)
    assert _slot_defaulted_warnings(again) == []


class _UnclaimedOpenBindLLM(ScriptedLLM):
    """Bind leaves crsTypeOfFlow open and claims no phrase for it."""

    async def generate_structured(self, *, prompt, system, schema):
        result, usage = await super().generate_structured(
            prompt=prompt, system=system, schema=schema
        )
        if schema.__name__ == "_UniversalBindOutput":
            result.bindings = [
                SlotBindingDraft(axis="how", property_dcid="crsTypeOfFlow", kind="unbound")
            ]
        return result, usage


def _posted_rank(
    query: str,
    variable: str,
    phrase: str,
    *,
    qualifiers: Sequence[str] = (),
    time_text: str | None = None,
) -> ResolveRequest:
    """The parsed door's request for `variable` at Kenya ranked over category by
    `phrase`, as a client posts it for `query`."""
    part = ParsedPart(
        variable_text=variable,
        entities=[ParsedEntity(text="Kenya")],
        operations=[Operation(verb="rank", phrase=phrase, over="category")],
        qualifiers=list(qualifiers),
        time_text=time_text,
    )
    return ResolveRequest(input=ParsedInput(parts=[part], raw_query=query, user_message=query))


def _rank_over_category(phrase: str, llm_type: type[ScriptedLLM]):
    return offline_resolve(
        _posted_rank(f"{phrase} for standard grants in Kenya", QUERY, phrase),
        graph=e2e_graph_for(QUERY),
        llm=llm_type(reading()),
        sdmx=EMPTY_SDMX,
    )


def test_an_operation_over_another_category_leaves_the_flow_default_in_place():
    """'top 5 sectors' names the sector slot, so standard grants still default the
    flow slot to ODA. The reply leaves the cooperation modality out, so it reads open and
    the family serves the member stating none, which the fixture holds no data for at
    Kenya: the part flags that read."""
    part = _rank_over_category("top 5 sectors", _UnclaimedOpenBindLLM).parts[0]

    assert isinstance(part, NoDataPart)
    assert part.no_data.flagged_match is not None
    flow_filter = filter_for(part.no_data.flagged_match, "crsTypeOfFlow")
    assert flow_filter.binding_kind == "set"
    assert [ref.ref for ref in flow_filter.refs] == _GE_ODA_FLOWS
    assert flow_filter.provenance == "declared_default"


def test_only_the_variable_an_operation_names_carries_it_or_sends_it_to_bind():
    """In a two-variable query the other leg's part and bind prompt stay untouched."""
    llm = ScriptedLLM(reading(QUERY, RESOLVE_DETECT_QUERY, qualifiers=["top 5 donors"]))
    graph = FakeGraph(
        nodes={**E2E_NODES, **RESOLVE_NODES},
        detect={
            QUERY: {"svs": [E2E_SV_DCID], "cosine_scores": [0.9]},
            RESOLVE_DETECT_QUERY: {"svs": [RESOLVE_SV], "entities": []},
        },
        resolve=RESOLVE_RESOLVE,
        obs=E2E_OBS,
    )
    response = offline_resolve(
        make_request("top 5 donors for standard grants and population in Kenya"),
        graph=graph,
        llm=llm,
        sdmx=EMPTY_SDMX,
    )

    by_variable = {part.variable_text: part for part in response.parts}
    rank = Operation(verb="rank", phrase="top 5 donors", over="origin")
    assert by_variable[QUERY].operations == [rank]
    assert by_variable[RESOLVE_DETECT_QUERY].operations == []
    assert "top 5 donors" in llm.bind_prompts[QUERY]
    assert "DROPPED QUALIFIERS" not in llm.bind_prompts[RESOLVE_DETECT_QUERY]
    assert _givers_noted(by_variable[QUERY]) == ["donors"]
    assert _givers_noted(by_variable[RESOLVE_DETECT_QUERY]) == []


def test_a_forecast_resolves_over_the_years_the_data_holds():
    """'standard grants in Kenya in 2030' forecasts: the target year leaves the dates,
    the part carries the operation named by that year, and nothing warns."""
    response = offline_resolve(
        make_request("standard grants in Kenya in 2030"),
        graph=e2e_graph_for(QUERY),
        llm=ScriptedLLM(reading(dates=[date("point", "2030")])),
        sdmx=EMPTY_SDMX,
    )

    part = response.parts[0]
    assert part.status == "definite"
    assert part.operations == [Operation(verb="forecast", phrase="2030", target_year=2030)]
    assert part.restatement is not None
    assert part.restatement.time_text is None
    assert part.restatement.operations == part.operations
    assert part.restatement.dates is None
    assert _query_qualifier_warnings(response) == []


@pytest.mark.parametrize("door", ["parsed", "dataset_resubmit"])
def test_a_reposted_forecast_part_keeps_its_target_year(door):
    """'forecast standard grants in Kenya to 2050': 2050 leaves the restatement's dates and
    rides on its forecast, so the part posted back on its own still forecasts to 2050."""
    response = offline_resolve(
        make_request("forecast standard grants in Kenya to 2050"),
        graph=e2e_graph_for(QUERY),
        llm=ScriptedLLM(reading(dates=[date("point", "2050")])),
        sdmx=EMPTY_SDMX,
    )
    forecast = Operation(verb="forecast", phrase="2050", target_year=2050)
    restatement = response.parts[0].restatement
    assert restatement is not None
    assert response.parts[0].operations == [forecast]
    assert (restatement.operations, restatement.dates) == ([forecast], None)

    reposted = offline_resolve(
        _posted(door, restatement),
        graph=e2e_graph_for(QUERY),
        llm=ScriptedLLM(reading()),
        sdmx=EMPTY_SDMX,
    )

    part = reposted.parts[0]
    assert part.status == "definite"
    assert part.operations == [forecast]
    assert part.restatement is not None
    assert part.restatement.operations == [forecast]


@pytest.mark.parametrize("door", ["parsed", "dataset_resubmit"])
def test_a_reposted_reader_forecast_keeps_its_target_year(door):
    """The future year of "standard grants in Kenya in 2050" that no source projects is a
    forecast (`operations.with_forecast`). Its restatement states the forecast, the year out of its
    dates, so the part posted back by a client on either door still forecasts to 2050."""
    posted = ParsedPart(
        variable_text=QUERY,
        entities=[ParsedEntity(text="Kenya")],
        dates=[ParsedDate(kind="point", start=2050)],
    )
    (interpreted,) = interpret_parts(
        [posted], pointer_prefixes=["/input/parts/0"], reader=reader_of(_READER_QUERY)
    ).parts
    forecast = Operation(verb="forecast", phrase="2050", target_year=2050)
    restatement = with_forecast(interpreted).restatement
    assert restatement is not None
    assert (restatement.operations, restatement.dates) == ([forecast], None)

    reposted = offline_resolve(
        _posted(door, restatement),
        graph=e2e_graph_for(QUERY),
        llm=ScriptedLLM(reading()),
        sdmx=EMPTY_SDMX,
    )

    assert reposted.parts[0].operations == [forecast]


def test_a_requested_edition_posted_as_a_qualifier_is_disclosed_as_not_applied():
    """A release the query asks for ("from the April 2025 World Economic Outlook") goes
    verbatim into the part's qualifiers, never its dates. The bind applies no release, so
    the answer reports the phrase as not applied, as the raw-text door does for an edition
    its source read marks (`source_scan.source_phrases`)."""
    phrase = "from the April 2025 World Economic Outlook"
    part = ParsedPart(
        variable_text=QUERY, entities=[ParsedEntity(text="Kenya")], qualifiers=[phrase]
    )
    response = offline_resolve(
        ResolveRequest(input=ParsedInput(parts=[part])),
        graph=e2e_graph_for(QUERY),
        llm=ScriptedLLM(reading()),
        sdmx=EMPTY_SDMX,
    )

    (answered,) = response.parts
    assert answered.status == "definite"
    assert _measures_not_applied(answered) == [phrase]


# ---------------------------------------------------------------------------
# entity_ambiguous: options and the ambiguous wording's slot token
# ---------------------------------------------------------------------------

_CONGO_NODES = {
    **E2E_NODES,
    "country/COD": {"label": "Democratic Republic of the Congo", "type": "Country"},
    "country/COG": {"label": "Republic of the Congo", "type": "Country"},
}


def _congo_graph() -> FakeGraph:
    return FakeGraph(
        nodes=_CONGO_NODES,
        detect={QUERY: {"svs": [E2E_SV_DCID], "cosine_scores": [0.9]}},
        resolve={"Kenya": E2E_KEN_DCID},
        obs={
            **E2E_OBS,
            f"{E2E_SV_DCID}|country/COD": [
                {"earliestDate": "2020", "latestDate": "2020", "obsCount": 3}
            ],
        },
    )


def _ambiguous_congo_llm() -> ScriptedLLM:
    return ScriptedLLM(
        reading(entities=["Kenya", entity("Congo", "destination")], qualifiers=["top 5 donors"])
    )


def _ambiguous_request() -> ResolveRequest:
    return ResolveRequest(
        input={"kind": "raw_text", "query": "top 5 donors for standard grants to Congo, Kenya"},
        response_options=ResolveOptions(),
    )


def test_an_ambiguous_part_carries_an_option_per_candidate_that_resolves_when_posted():
    """Each option pins Kenya, pins Congo to its candidate, and keeps the rank's words;
    posting the DRC option's part as a dataset_resubmit parsed entry resolves."""
    graph = _congo_graph()
    response = offline_resolve(
        _ambiguous_request(), graph=graph, llm=_ambiguous_congo_llm(), sdmx=EMPTY_SDMX
    )

    part = response.parts[0]
    assert isinstance(part, NoDataPart)
    assert part.no_data.reason == "entity_ambiguous"
    candidates = part.no_data.ambiguous_entities[0].candidates
    options = part.no_data.options
    assert [(o.mentions, o.label) for o in options] == [(["Congo"], c.label) for c in candidates]
    rank = Operation(verb="rank", phrase="top 5 donors", over="origin")
    for option, candidate in zip(options, candidates, strict=True):
        (query_part,) = option.data_query.parts
        assert query_part.variable_text == QUERY
        assert query_part.qualifiers == ["top 5 donors"]
        assert [(e.text, e.role_text, e.dcid) for e in query_part.entities or ()] == [
            ("Kenya", None, E2E_KEN_DCID),
            ("Congo", "to", candidate.ref),
        ]

    (picked,) = [o for o in options if o.data_query.parts[0].entities[1].dcid == "country/COD"]
    resubmitted = offline_resolve(
        ResolveRequest(
            input=DatasetResubmitInput(
                entries=[ResubmitParsedEntry(part=picked.data_query.parts[0])]
            )
        ),
        graph=graph,
        llm=_ambiguous_congo_llm(),
        sdmx=EMPTY_SDMX,
    )

    (resolved,) = resubmitted.parts
    assert resolved.status == "definite"
    assert resolved.operations == [rank]
    assert {e.ref for e in resolved.spec.resolved.entities} >= {"country/COD", E2E_KEN_DCID}


def test_a_group_named_beside_an_ambiguous_wording_is_echoed_unpinned():
    """Each option echoes a resolver group by its text and the role its words state, with no
    dcid: pinning it to one member's dcid would resubmit that member for the group."""
    g7 = ("CAN", "DEU", "FRA", "GBR", "ITA", "JPN", "USA")
    graph = FakeGraph(
        nodes={
            **_CONGO_NODES,
            **{f"country/{iso}": {"label": iso, "type": "Country"} for iso in g7},
        },
        detect={QUERY: {"svs": [E2E_SV_DCID], "cosine_scores": [0.9]}},
        resolve={},
        obs=E2E_OBS,
    )
    llm = ScriptedLLM(reading(entities=[entity("G7", "origin"), entity("Congo", "destination")]))
    request = ResolveRequest(
        input={"kind": "raw_text", "query": "standard grants from the G7 to Congo"},
        response_options=ResolveOptions(),
    )

    part = offline_resolve(request, graph=graph, llm=llm, sdmx=EMPTY_SDMX).parts[0]

    assert isinstance(part, NoDataPart)
    assert part.no_data.reason == "entity_ambiguous"
    options = part.no_data.options
    assert [o.data_query.parts[0].entities for o in options] == [
        [
            ParsedEntity(text="G7", role_text="from", members=False),
            ParsedEntity(text="Congo", role_text="to", dcid=dcid, members=False),
        ]
        for dcid in ("country/COD", "country/COG")
    ]


def test_an_ambiguous_wording_is_its_own_slot_token_in_the_sentence():
    """The envelope sentence marks "Congo" as a slot token with the part's index and the
    role the query gave it, and the text still reads as before."""
    response = offline_resolve(
        _ambiguous_request(), graph=_congo_graph(), llm=_ambiguous_congo_llm(), sdmx=EMPTY_SDMX
    )

    part = response.parts[0]
    assert isinstance(part, NoDataPart)
    plan = response.sentence_plan or []
    (token,) = [t for t in plan if t.kind == "slot"]
    assert token.text == "Congo"
    assert token.part_index == 0
    assert token.role == "destination"
    assert token.entity_refs == []
    assert token.binding_ref is None
    assert response.rendered_sentence == part.rendered_sentence
    assert "".join(t.text for t in plan) == response.rendered_sentence
    assert response.rendered_sentence.startswith('"Congo" matches more than one entity')


def test_an_ambiguous_name_on_both_axes_asks_each_end_and_restates_both():
    """Congo named on both axes asks one choice per end, and the restatement lists it once
    per axis. Each option pins its candidate on its own end alone, beside Kenya pinned, and
    keeps the rank's words."""
    llm = ScriptedLLM(
        reading(
            entities=["Kenya", entity("Congo", "origin"), entity("Congo", "destination")],
            qualifiers=["top 5 donors"],
        )
    )
    response = offline_resolve(
        ResolveRequest(
            input={
                "kind": "raw_text",
                "query": "top 5 donors for standard grants from Congo to Congo, Kenya",
            }
        ),
        graph=_congo_graph(),
        llm=llm,
        sdmx=EMPTY_SDMX,
    )

    part = response.parts[0]
    assert isinstance(part, NoDataPart)
    assert part.no_data.reason == "entity_ambiguous"
    assert part.restatement is not None
    assert [(e.text, e.role_text) for e in part.restatement.entities or ()] == [
        ("Kenya", None),
        ("Congo", "from"),
        ("Congo", "to"),
    ]
    assert [group.text for group in part.no_data.ambiguous_entities] == ["Congo", "Congo"]
    assert len(part.no_data.options) == 4
    candidates = ("country/COD", "country/COG")
    ends = [(0, dcid, None) for dcid in candidates] + [(1, None, dcid) for dcid in candidates]
    for option, (group, origin, destination) in zip(part.no_data.options, ends, strict=True):
        assert option.entity_choice == group
        (query_part,) = option.data_query.parts
        assert query_part.variable_text == QUERY
        assert query_part.qualifiers == ["top 5 donors"]
        assert [(e.text, e.role_text, e.dcid) for e in query_part.entities or ()] == [
            ("Kenya", None, E2E_KEN_DCID),
            ("Congo", "from", origin),
            ("Congo", "to", destination),
        ]


# ---------------------------------------------------------------------------
# Operations through the parsed doors' bind
# ---------------------------------------------------------------------------


def _raw_text_rank_bind_prompt() -> tuple[str, ParsedPart, list[Operation]]:
    """Resolve the rank query on the raw-text door; return its bind prompt, the
    restatement a client would post back, and the part's operations."""
    llm = ScriptedLLM(reading(qualifiers=["top 5 donors"]))
    response = offline_resolve(
        make_request("top 5 donors for standard grants in Kenya"),
        graph=e2e_graph_for(QUERY),
        llm=llm,
        sdmx=EMPTY_SDMX,
    )
    restatement = response.parts[0].restatement
    assert restatement is not None
    return llm.bind_prompts[QUERY], restatement, response.parts[0].operations


def _posted(door: str, part: ParsedPart) -> ResolveRequest:
    if door == "parsed":
        return ResolveRequest(input=ParsedInput(parts=[part]))
    return ResolveRequest(input=DatasetResubmitInput(entries=[ResubmitParsedEntry(part=part)]))


@pytest.mark.parametrize("door", ["parsed", "dataset_resubmit"])
def test_a_posted_rank_operation_reaches_bind_as_the_raw_text_door_sends_it(door):
    """Posting the raw-text door's restatement back sends its operation phrase to bind
    beside the dropped phrases, so the donor axis stays open and the answer keeps the
    shape and the rank the raw-text door gave it."""
    raw_prompt, restatement, operations = _raw_text_rank_bind_prompt()
    llm = ScriptedLLM(reading())
    response = offline_resolve(
        _posted(door, restatement), graph=e2e_graph_for(QUERY), llm=llm, sdmx=EMPTY_SDMX
    )

    part = response.parts[0]
    assert part.status == "definite"
    assert part.operations == operations
    assert operations == [Operation(verb="rank", phrase="top 5 donors", over="origin")]
    assert not any(e.role == "origin" for e in part.spec.resolved.entities)
    assert _dropped_section(llm.bind_prompts[QUERY]) == _dropped_section(raw_prompt)
    assert "  top 5 donors" in llm.bind_prompts[QUERY]


@pytest.mark.parametrize("door", ["parsed", "dataset_resubmit"])
def test_a_reposted_ranked_qualifier_answers_with_its_rank(door):
    """A reader's restatement keeps "top 5 donors" as a qualifier with no operation. Posted
    back on either door, the part reads it as the rank it reads on the parsed door
    (`parsed_fields.read_qualifiers`) and answers with that rank."""
    part = ParsedPart(
        variable_text=QUERY, entities=[ParsedEntity(text="Kenya")], qualifiers=["top 5 donors"]
    )
    response = offline_resolve(
        _posted(door, part),
        graph=e2e_graph_for(QUERY),
        llm=ScriptedLLM(reading()),
        sdmx=EMPTY_SDMX,
    )

    assert response.parts[0].operations == [
        Operation(verb="rank", phrase="top 5 donors", over="origin")
    ]


@pytest.mark.parametrize("door", ["parsed", "dataset_resubmit"])
def test_a_posted_part_without_operations_sends_bind_no_dropped_phrases(door):
    """A part with no operations adds nothing to bind's prompt, so recorded bind
    responses for the parsed doors still replay."""
    llm = ScriptedLLM(reading())
    part = ParsedPart(variable_text=QUERY, entities=[ParsedEntity(text="Kenya")])
    offline_resolve(_posted(door, part), graph=e2e_graph_for(QUERY), llm=llm, sdmx=EMPTY_SDMX)

    assert "DROPPED QUALIFIERS" not in llm.bind_prompts[QUERY]


@pytest.mark.parametrize("door", ["parsed", "dataset_resubmit"])
def test_a_requested_all_claim_on_a_posted_operation_phrase_opens_its_slot(door):
    """A requested_all claim on a posted operation phrase suppresses the declared
    crsTypeOfFlow default, as it does on the raw-text door."""
    phrase = "top 5 flow types"
    part = ParsedPart(
        variable_text=QUERY,
        entities=[ParsedEntity(text="Kenya")],
        operations=[Operation(verb="rank", phrase=phrase, over="category")],
    )
    response = offline_resolve(
        _posted(door, part),
        graph=e2e_graph_for(QUERY),
        llm=ScriptedLLM(reading(), requested_all_phrase=phrase),
        sdmx=EMPTY_SDMX,
    )

    resolved = response.parts[0]
    assert resolved.status == "definite"
    flow_filter = filter_for(resolved.spec, "crsTypeOfFlow")
    assert flow_filter.binding_kind == "unbound"
    assert flow_filter.provenance != "declared_default"


@pytest.mark.parametrize("door", ["parsed", "dataset_resubmit"])
def test_a_posted_operation_over_a_named_category_opens_its_slot_with_no_bind_claim(door):
    """A posted rank over flow types keeps the flow slot open as the raw-text door does,
    with bind claiming nothing."""
    part = ParsedPart(
        variable_text=QUERY,
        entities=[ParsedEntity(text="Kenya")],
        operations=[Operation(verb="rank", phrase="top 5 flow types", over="category")],
    )
    response = offline_resolve(
        _posted(door, part),
        graph=e2e_graph_for(QUERY),
        llm=_UnclaimedOpenBindLLM(reading()),
        sdmx=EMPTY_SDMX,
    )

    flow_filter = filter_for(response.parts[0].spec, "crsTypeOfFlow")
    assert flow_filter.binding_kind == "unbound"
    assert flow_filter.provenance != "declared_default"


@pytest.mark.parametrize("door", ["raw_text", "parsed", "dataset_resubmit"])
def test_every_door_the_registry_names_warns_slot_defaulted(door):
    """A part asking for "aid flows" to Kenya defaults the flow to ODA and warns
    slot_defaulted on each resolve door, and the registry row names that door."""
    part = ParsedPart(variable_text="aid flows", entities=[ParsedEntity(text="Kenya")])
    request = make_request("aid flows to Kenya") if door == "raw_text" else _posted(door, part)
    response = offline_resolve(
        request,
        graph=e2e_graph_for("aid flows"),
        llm=OpenFlowAndSectorBindLLM(reading("aid flows")),
        sdmx=EMPTY_SDMX,
    )

    flow_filter = filter_for(response.parts[0].spec, "crsTypeOfFlow")
    assert flow_filter.provenance == "declared_default"
    assert _slot_defaulted_warnings(response) == [_ODA_DEFAULT_NOTE]
    doors = {
        door
        for mapping in load_registry()[SLOT_DEFAULTED].mappings
        if mapping.endpoint == "search.resolve"
        for door in mapping.doors or ()
    }
    assert door in doors


def _dropped_section(prompt: str) -> list[str]:
    """Return the bind prompt's dropped-qualifier block, header through its last item."""
    lines = prompt.splitlines()
    start = next(i for i, line in enumerate(lines) if "DROPPED QUALIFIERS" in line)
    end = next(
        (i for i in range(start + 1, len(lines)) if not lines[i].startswith("  ")), len(lines)
    )
    return lines[start:end]
