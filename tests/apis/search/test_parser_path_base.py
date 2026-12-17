"""The base a parser reading names for a ratio or share holds the bind to the series that
divide by it. The service's reading is scripted; the raw-text door reads it through the
parsed door with the release's own vocabulary, so "GDP" names the graph's "Nominal gross
domestic product" by the declared measure that both name."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.models.doors.request import RawTextInput, ResolveRequest
from dfo_apis.search.models.doors.response import Resolution, ResolveResponse
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.reading.model_reads import extract as extract_module
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.clients import parser_service
from dfo_data_tools.platform.cloud_run_auth import CloudRunAuthError, IdTokenMinter
from search.engine.core import resolve_async
from search.engine.entry import raw_text
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.test_per_capita_guard_unresolved_denominator import (
    _GDP_REAL,
    _GNI_REAL,
    _IDS_SHARE_OF_GNI,
    _ids_node,
    _ReadingLLM,
    _sv_node,
)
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

    async def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the Gemini extraction was called")

    monkeypatch.setattr(extract_module, "extract", refuse)
    monkeypatch.setattr(raw_text, "extract", refuse)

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
        resolve_async(request, graph=graph, llm=_ReadingLLM(elect), sdmx=FakeSdmxClient())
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
    shape = answer.model_dump()["entry"]["identity"]["shape"]
    assert shape["measurement_denominator"] == {"ref": denominator}
    assert "denominator_unverified" not in [warning.code for warning in answer.warnings]
