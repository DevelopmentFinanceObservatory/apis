"""The base a parser reading names for a ratio or share holds the bind to the series that
divide by it. The service's reading is scripted; the raw-text door reads it through the
parsed door with the release's own vocabulary, so "GDP" names the graph's "Nominal gross
domestic product" by the declared measure that both name."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import httpx
import pytest

from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.models.request import RawTextInput, ResolveRequest
from dfo_apis.search.models.response import Resolution, ResolveResponse
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_apis.search.runtime.clients import parser_service
from dfo_apis.v2.answer.projection import project
from dfo_apis.v2.answer.request_map import to_resolve_request
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    Catalogue,
    ProvenanceRow,
    SourceRef,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from dfo_data_tools.platform.cloud_run_auth import CloudRunAuthError, IdTokenMinter
from search.engine.core import resolve_async
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.test_per_capita_guard_unresolved_denominator import (
    _GDP_REAL,
    _GNI_REAL,
    _IDS_SHARE_OF_GNI,
    _ids_node,
    _ReadingLLM,
    _sv_node,
)
from tests.apis.v2.answer.conftest import CONTEXT
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_DEBT_SHARE_OF_GDP = "Amount_Debt_Test_AsFractionOf_" + _GDP_REAL
_SHARE_OF_GNI = "Outstanding external debt (% of GNI)"
_SHARE_OF_GDP = "External debt (% of GDP)"
_NODES: dict[str, dict] = {
    "country/GHA": {"label": "Ghana", "type": "Country"},
    _GDP_REAL: _sv_node("Nominal gross domestic product", "EconomicActivity", "amount"),
    _GNI_REAL: _sv_node("Gross national income", "EconomicUnit", "primaryIncome"),
    _IDS_SHARE_OF_GNI: _ids_node(
        _SHARE_OF_GNI, "DT.DOD.DECT.GN.ZS", qualifier=None, denominator=_GNI_REAL
    ),
    _DEBT_SHARE_OF_GDP: _sv_node(_SHARE_OF_GDP, "Debt", "amount", denominator=_GDP_REAL),
}
_MENU = [_IDS_SHARE_OF_GNI, _DEBT_SHARE_OF_GDP]


class _AnyQueryGraph(FakeGraph):
    """Recalls `_MENU`, in that order, for whatever query the fan-out detects."""

    def detect_legs(self, query: str):
        scores = [0.9 - 0.01 * i for i in range(len(_MENU))]
        self._detect[query] = {"svs": _MENU, "cosine_scores": scores}
        return super().detect_legs(query)


def _resolve(monkeypatch, query: str, part: dict, *, elect: str) -> ResolveResponse:
    """Resolve `query` on the raw-text door with the parser service reading it as `part`
    about Ghana, bind electing the shape labelled `elect`, and every shape holding data."""
    target = {"kind": "resolution", "parts": [part], "entities": [{"text": "Ghana"}]}
    update = {
        "parser_service_url": "http://parser.test",
        "parser_service_timeout_s": 5.0,
        "parser_service_model": "parser-test",
        "parser_fallback_model": "fallback-test",
    }
    monkeypatch.setattr(config, "SETTINGS", config.settings().model_copy(update=update))
    body = {"parsed": {}, "target": target, "route": "fast", "model": "parser-test", "ms": {}}

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    monkeypatch.setattr(
        parser_service,
        "_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    def no_token(audience: str) -> str:
        raise CloudRunAuthError(f"no service account for {audience}")

    minter = IdTokenMinter(fetch_token=no_token)
    monkeypatch.setattr(parser_service, "id_token_minter", lambda: minter)

    def materialise(shape, *args, **kwargs) -> Materialised:
        return Materialised(
            sv_dcids=list(shape.sv_arc_facts),
            has_data=True,
            coverage=CoverageBare(has_data=True, window=None),
            available_at_place=None,
            member_facts={
                sv: ArcsMemberFacts(arcs=_NODES[sv]["arcs"]) for sv in shape.sv_arc_facts
            },
        )

    monkeypatch.setattr("search.engine.region.materialise_step.materialise", materialise)
    graph = _AnyQueryGraph(nodes=_NODES, resolve={"Ghana": "country/GHA"}, obs={})
    request = ResolveRequest(input=RawTextInput(query=query))
    return asyncio.run(
        resolve_async(
            request,
            identity_version="spec1",
            graph=graph,
            llm=_ReadingLLM(elect),
            sdmx=FakeSdmxClient(),
        )
    )


def _materialise_every_shape(monkeypatch) -> None:
    def materialise(shape, *args, **kwargs) -> Materialised:
        return Materialised(
            sv_dcids=list(shape.sv_arc_facts),
            has_data=True,
            coverage=CoverageBare(has_data=True, window=None),
            available_at_place=None,
            member_facts={
                sv: ArcsMemberFacts(arcs=_NODES[sv]["arcs"]) for sv in shape.sv_arc_facts
            },
        )

    monkeypatch.setattr("search.engine.region.materialise_step.materialise", materialise)


def _resolve_parts(parts: list[dict], *, elect: str) -> ResolveResponse:
    """Resolve a route 4 `parts` body about Ghana on the parsed door, bind electing the
    shape labelled `elect`."""
    request = to_resolve_request({"parts": parts})
    assert isinstance(request, ResolveRequest)
    graph = _AnyQueryGraph(nodes=_NODES, resolve={"Ghana": "country/GHA"}, obs={})
    return asyncio.run(
        resolve_async(
            request,
            identity_version="spec1",
            graph=graph,
            llm=_ReadingLLM(elect),
            sdmx=FakeSdmxClient(),
        )
    )


_IN_THE_MEASURE = (
    "Ghana debt to GDP ratio",
    {"measure": "debt to GDP ratio", "quantity": {"form": "rate", "base": "GDP"}},
)
_IN_A_QUALIFIER = (
    "Ghana debt above 60% of GDP",
    {
        "measure": "debt",
        "quantity": {"form": "share", "base": "GDP"},
        "qualifiers": ["above 60% of GDP"],
    },
)
# The service posts no quantity, which reads as a plain amount; the measure still names GDP.
_OMITTED = ("Ghana debt to GDP ratio", {"measure": "debt to GDP ratio"})


@pytest.mark.parametrize(
    ("reading", "elect", "denominator"),
    [
        (_IN_THE_MEASURE, _SHARE_OF_GDP, _GDP_REAL),
        (_IN_THE_MEASURE, _SHARE_OF_GNI, None),
        (_IN_A_QUALIFIER, _SHARE_OF_GNI, None),
        (_OMITTED, _SHARE_OF_GDP, _GDP_REAL),
        (_OMITTED, _SHARE_OF_GNI, None),
    ],
    ids=[
        "measure-elects-gdp",
        "measure-elects-gni",
        "qualifier-elects-gni",
        "omitted-elects-gdp",
        "omitted-elects-gni",
    ],
)
def test_a_named_base_holds_the_bind_to_the_series_dividing_by_it(
    monkeypatch, reading, elect, denominator
) -> None:
    """A posted base of "GDP", in the measure or in a qualifier filtering on the value,
    names the graph's nominal GDP, as does "to GDP" in a measure posted with no quantity.
    The share of GDP answers with no warning, and the share of GNI refuses
    `denominator_not_available`."""
    query, part = reading
    response = _resolve(monkeypatch, query, part, elect=elect)
    assert isinstance(response, Resolution)
    (answer,) = response.parts

    if denominator is None:
        assert answer.status == "no_data"
        assert answer.no_data.reason == "denominator_not_available"
        return
    assert answer.status == "definite"
    shape = answer.spec.definition.identity.model_dump()["shape"]
    assert shape["measurement_denominator"] == {"ref": denominator}
    assert "denominator_unverified" not in [warning.code for warning in answer.warnings]


_GHANA = [{"text": "Ghana"}]
_SHARE_OF_GDP_PART = {
    "text": "debt as a share of GDP",
    "entities": _GHANA,
    "quantity": {"form": "share", "base": "GDP"},
}
_UNWRITTEN_BASE = {
    "text": "debt as a share of exports",
    "entities": _GHANA,
    "quantity": {"form": "share", "base": "GDP"},
}
_HYPHENATED_BASE = {
    "text": "debt-to-GDP ratio",
    "entities": _GHANA,
    "quantity": {"form": "rate", "base": "GDP"},
}


def _gdp_warnings(warnings) -> list:
    return [
        w
        for w in warnings
        if w["code"] == "query_qualifier_dropped" and '"GDP"' in w.get("detail", "")
    ]


def test_route_4_warns_on_the_part_whose_posted_base_no_base_is_read_from(monkeypatch) -> None:
    """Under route 4's switch (`AnswerProfile.unread_base_warned`) the part whose words do not ground its
    posted base GDP carries `query_qualifier_dropped` naming it, on its own part after the
    engine collapses the duplicate first part, and the parts whose words ground it ("share
    of GDP", "debt-to-GDP ratio") carry none. The same request outside the switch, as the
    version 1 parsed door runs it, carries no such warning."""
    _materialise_every_shape(monkeypatch)
    parts = [_SHARE_OF_GDP_PART, _SHARE_OF_GDP_PART, _UNWRITTEN_BASE, _HYPHENATED_BASE]
    with answering(AnswerProfile(unread_base_warned=True)):
        warned = _resolve_parts(parts, elect=_SHARE_OF_GDP)
    answer = project(warned, context=CONTEXT)
    by_question = {part["question"]: part for part in answer["parts"]}
    assert set(by_question) == {part["text"] for part in parts}
    assert _gdp_warnings(by_question["debt as a share of exports"].get("warnings", ()))
    for text in ("debt as a share of GDP", "debt-to-GDP ratio"):
        assert not _gdp_warnings(by_question[text].get("warnings", ())), text

    v1 = _resolve_parts(parts, elect=_SHARE_OF_GDP)
    assert isinstance(v1, Resolution)
    assert not any('"GDP"' in w.message for part in v1.parts for w in part.warnings)


def test_route_4_leaves_a_question_body_base_the_reading_posted_unwarned(monkeypatch) -> None:
    """A question body's base comes from the engine's reading, so route 4 does not set
    `unread_base_warned` for it (`test_route`): a reading of "debt as a share of exports" that
    posts base GDP answers with no `query_qualifier_dropped` for GDP. The same reading
    with it set warns, so the reading does carry an ungrounded base."""
    query = "Ghana debt as a share of exports"
    part = {"measure": "debt as a share of exports", "quantity": {"form": "share", "base": "GDP"}}
    answer = _resolve(monkeypatch, query, part, elect=_SHARE_OF_GDP)
    parts = project(answer, context=CONTEXT)["parts"]
    assert parts
    assert not [w for p in parts for w in _gdp_warnings(p.get("warnings", ()))]

    with answering(AnswerProfile(unread_base_warned=True)):
        control = _resolve(monkeypatch, query, part, elect=_SHARE_OF_GDP)
    parts = project(control, context=CONTEXT)["parts"]
    assert [w for p in parts for w in _gdp_warnings(p.get("warnings", ()))]


@pytest.mark.parametrize(
    ("excluded", "left_out_sources"),
    [("Togo", []), ("World Bank", [("dc/s/WorldBank", "exclude")])],
    ids=["place", "organisation"],
)
def test_route_4_answers_an_excluded_entity_as_the_contract_states(
    monkeypatch, bind_catalogue: Callable[[Catalogue], None], excluded: str, left_out_sources
) -> None:
    """`AnswerEntity.exclude`: an excluded organisation that publishes a source leaves that
    source out, with no warning. Any other excluded entity, a place here, is not subtracted:
    the part answers without it and warns `query_qualifier_dropped` naming it."""
    rows = [
        ProvenanceRow(
            id=f"provenance/{name}",
            data_commons=DFO,
            source=SourceRef(ref=f"dc/s/{publisher.replace(' ', '')}", label=publisher),
            name=name,
            url="https://example.org",
        )
        for name, publisher in [("IDS", "World Bank"), ("CRS", "OECD")]
    ]
    bind_catalogue(FakeCatalogue(provenances={row.id: row for row in rows}))
    _materialise_every_shape(monkeypatch)
    entities = [{"text": "Ghana"}, {"text": excluded, "exclude": True}]
    answer = _resolve_parts(
        [{"text": "debt as a share of GDP", "entities": entities}], elect=_SHARE_OF_GDP
    )
    assert isinstance(answer, Resolution)
    (part,) = answer.parts
    assert part.restatement is not None
    sources = [(m.ref, m.polarity) for m in part.restatement.sources or ()]
    assert sources == left_out_sources
    (projected,) = project(answer, context=CONTEXT)["parts"]
    dropped = [
        w["detail"] for w in projected.get("warnings", ()) if w["code"] == "query_qualifier_dropped"
    ]
    assert dropped == (
        []
        if left_out_sources
        else [f'The requested qualifier "except {excluded}" was not applied.']
    )
