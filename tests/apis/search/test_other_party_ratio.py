"""A ratio asked over one party's total where every reading held divides by the other's.

DAC2a states ODA per person in the recipient country (`DatasetDeclaration.ratio_base_axis`),
so it holds no ODA per person in Sweden. The part refuses, says what is held, and offers it
as requests that answer. Each case posts a parsed part to the composed search app over
offline doubles and reads the answer route 4 projects from it.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dfo_apis.search.models.doors.response import Resolution
from dfo_apis.search.reading.matches.quantity import without_ratio
from dfo_apis.search.render.parts.no_data import OtherPartyRatio, other_party_sentence
from dfo_apis.v2.answer import request_map
from dfo_apis.v2.answer.projection import project
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from search.engine.region import phase_rank_bind
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_choice_options import ShapeZeroLLM
from tests.apis.search.test_status_rule import _index_row_node
from tests.apis.v2.answer.conftest import CONTEXT, schema_errors
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_TOTAL = "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal"
_PER_CAPITA = f"{_TOTAL}_AsAFractionOf_Count_Person"
_SWE, _KEN = "country/SWE", "country/KEN"
_YEARS = [2020, 2021, 2022]
_FLOW = RoleNames(donor="financingProvider", recipient="financingRecipient")
_PER_PERSON = {"form": "per_person"}


def _node(series: str) -> dict:
    """The graph node of the index row `series`, with no denominator arc on a total."""
    node = _index_row_node(series)
    if series == _TOTAL:
        del node["arcs"]["measurementDenominator"]
    return node


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Sweden gives to Kenya and receives nothing, in DAC2a's total and per-person ODA."""
    series = (_PER_CAPITA, _TOTAL)
    patch_coverage(
        monkeypatch,
        [(sv, f"f_{i}", _SWE, _KEN, _YEARS) for i, sv in enumerate(series)],
        role_names=dict.fromkeys(series, _FLOW),
    )
    graph = FakeGraph(
        nodes={
            _SWE: {"label": "Sweden", "type": "Country"},
            _KEN: {"label": "Kenya", "type": "Country"},
            **{sv: _node(sv) for sv in series},
        },
        detect={
            text: {"svs": list(series), "cosine_scores": [0.9, 0.85]}
            for text in ("ODA per capita", "ODA", "aid per person")
        },
        resolve={"Sweden": _SWE, "Kenya": _KEN},
        obs={},
    )
    app = search_app(
        graph=graph, resolver=make_resolver(graph), llm=ShapeZeroLLM(), sdmx=FakeSdmxClient()
    )
    return TestClient(app, raise_server_exceptions=False)


def _answer(client: TestClient, body: dict) -> dict:
    """The one part route 4 answers `body` with."""
    request = request_map.to_resolve_request(body)
    response = client.post(
        "/api/search/resolve", json={"input": request.input.model_dump(mode="json")}
    )
    assert response.status_code == 200, response.text
    answer = project(Resolution.model_validate(response.json()), context=CONTEXT)
    assert schema_errors(answer) == []
    (part,) = answer["parts"]
    return part


def _ask(text: str, *entities: dict) -> dict:
    return {"parts": [{"text": text, "quantity": _PER_PERSON, "entities": list(entities)}]}


@pytest.mark.parametrize("role", [{"role": "provider"}, {}], ids=["from-sweden", "no-direction"])
def test_a_ratio_over_the_provider_refuses_and_offers_what_is_held(client, role) -> None:
    """Both wordings refuse, state no series, and offer the figures per recipient and
    Sweden's total. Each offer, posted unchanged, answers from the series it names."""
    part = _answer(client, _ask("ODA per capita", {"text": "Sweden", **role}))

    assert part["status"] == "no_data", part
    refusal = part["refusal"]
    assert refusal["code"] == "denominator_not_available"
    assert "dataset" not in part
    held = (
        "The data held is per person in the recipient country, not per person in Sweden. "
        'Each provider\'s total "ODA" is held too.'
    )
    assert held in part["sentence"]
    assert held in refusal["detail"]
    assert "No other dataset serves this." not in refusal["detail"]
    per_recipient, total = refusal["alternatives"]
    assert (per_recipient["label"], total["label"]) == (
        "ODA per capita from Sweden, for each recipient",
        "Total ODA from Sweden",
    )
    sweden = {"origin": [_SWE]}
    assert _served(client, per_recipient["ask"]) == ("Count_Person", sweden, ["destination"])
    assert _served(client, total["ask"])[:2] == (None, sweden)


def _served(client: TestClient, body: dict) -> tuple[str | None, dict, list[str] | None]:
    """The denominator the definite engine answer to `body` divides by, the entities it
    binds, and the sides it lists member by member."""
    request = request_map.to_resolve_request(body)
    response = client.post(
        "/api/search/resolve", json={"input": request.input.model_dump(mode="json")}
    )
    (part,) = response.json()["parts"]
    assert part["status"] == "definite", part
    identity = part["spec"]["definition"]["identity"]
    denominator = part["spec"]["resolved"]["shape"].get("measurement_denominator") or {}
    return denominator.get("ref"), identity["entities"], identity.get("open_roles")


@pytest.mark.parametrize(
    ("text", "entities"),
    [
        ("aid per person", [("Kenya", "recipient"), ("Sweden", "provider")]),
        ("ODA per capita", [("Kenya", "recipient"), ("Sweden", "provider")]),
        ("ODA per capita", [("Kenya", "recipient")]),
        ("ODA per capita", [("Kenya", None)]),
    ],
)
def test_a_ratio_over_the_recipient_answers(client, text, entities) -> None:
    rows = [{"text": name, **({"role": role} if role else {})} for name, role in entities]

    denominator, bound, _open = _served(client, _ask(text, *rows))
    assert denominator == "Count_Person"
    assert bound["destination"] == [_KEN]


def test_the_refusal_rests_on_the_declared_base(client, monkeypatch) -> None:
    """With no declared base the same question answers from the same series."""
    datasets = get_index().datasets
    dac2a = "provenance/OECDDAC2A"
    monkeypatch.setitem(datasets, dac2a, dataclasses.replace(datasets[dac2a], ratio_base_axis=None))

    asked = _ask("ODA per capita", {"text": "Sweden", "role": "provider"})
    assert _served(client, asked)[0] == "Count_Person"


@pytest.mark.parametrize(
    ("ratio", "places", "sentence"),
    [
        (
            OtherPartyRatio("origin", "other", "Gross national income", total_held=False),
            ["Kenya", "Uganda"],
            "The data held is a share of the gross national income of the provider country, "
            "not of Kenya and Uganda.",
        ),
        (
            OtherPartyRatio("destination", "area", None, total_held=False),
            [],
            "The data held is per unit of land area in the recipient country, not in the "
            "provider country.",
        ),
    ],
)
def test_the_sentence_names_the_total_held(ratio, places, sentence) -> None:
    assert other_party_sentence(ratio, places=places, measure="ODA") == sentence


@pytest.mark.parametrize(
    ("text", "measure"),
    [
        ("ODA per capita", "ODA"),
        ("per-capita ODA", "ODA"),
        ("humanitarian aid (per person)", "humanitarian aid"),
        ("ODA as a share of GNI", "ODA"),
        ("ODA as % of GNI", "ODA"),
        ("share of GNI", None),
        ("share of ODA per capita", None),
        ("ODA", None),
    ],
)
def test_the_measure_without_its_ratio(text: str, measure: str | None) -> None:
    assert without_ratio(text) == measure


@pytest.mark.parametrize(
    ("ratio_reads", "flow_reads", "nearest_is_flow", "asked"),
    [
        ({"oda"}, {"oda"}, False, True),
        # "health ODA per capita": the flow reads a word the ratio leaves unread.
        ({"oda"}, {"oda", "health"}, False, False),
        # "aid per person" names no code, so the nearest reading says which measure it is.
        (set(), set(), True, True),
        (set(), set(), False, False),
    ],
)
def test_a_ratio_is_the_measure_asked_for(
    monkeypatch: pytest.MonkeyPatch,
    ratio_reads: set[str],
    flow_reads: set[str],
    nearest_is_flow: bool,
    asked: bool,
) -> None:
    def shape(reads: set[str]) -> SimpleNamespace:
        return SimpleNamespace(pop_type_dcid="FinancialFlow", meas_prop_dcid="amount", reads=reads)

    ratio, flow = (SimpleNamespace(shape=shape(reads)) for reads in (ratio_reads, flow_reads))
    monkeypatch.setattr(phase_rank_bind, "shape_vocabulary", lambda _shape: frozenset({"codes"}))
    monkeypatch.setattr(
        phase_rank_bind,
        "for_shape",
        lambda _matches, one: [
            SimpleNamespace(code_system="codes", phrase=phrase) for phrase in one.reads
        ],
    )
    state = SimpleNamespace(
        pinned_part_matches=(), interpretations=SimpleNamespace(interpretations=(ratio, flow))
    )
    nearest = flow if nearest_is_flow else None
    assert phase_rank_bind._asked_ratio(state, ratio.shape, nearest) is asked
