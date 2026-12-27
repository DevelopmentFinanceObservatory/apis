"""Legacy HTTP assertions retained for rollback."""

import dataclasses

import pytest
from fastapi.testclient import TestClient

import tests.apis.search.test_other_party_ratio as shared
from dfo_apis.search.models.response import Resolution
from dfo_apis.search.runtime.errors import DefaultScopeIndexSourcedError
from dfo_apis.v2.answer import request_map
from dfo_apis.v2.answer.projection import project
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.region import phase_rank_bind, pipeline
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_choice_options import ShapeZeroLLM
from tests.apis.search.test_other_party_ratio import (
    _FLOW,
    _HEALTH,
    _KEN,
    _KOR,
    _PER_CAPITA,
    _SWE,
    _TOTAL,
    _YEARS,
    _ask,
    _NearestLLM,
    _node,
)
from tests.apis.v2.answer.conftest import CONTEXT, schema_errors
from tests.fixtures import FakeGraph, make_resolver

pytestmark = shared.pytestmark


def test_a_declined_ratio_describes_no_series(monkeypatch) -> None:
    """The binder declines Kenya's ODA per person and names it as nearest. The part elected
    nothing, so its sentence describes no series and its dataset is absent."""
    series = (_PER_CAPITA, _TOTAL)
    rows = [(sv, f"f_{sv}", _SWE, _KEN, _YEARS) for sv in series]
    client = _client(monkeypatch, series, rows, _NearestLLM())
    asked = _ask("ODA per capita", {"text": "Kenya", "role": "recipient"})
    engine = _part(client, asked)["no_data"]
    assert (engine.get("elected_count"), bool(engine.get("flagged_match"))) == (None, True)
    part = _answer(client, asked)
    assert "dataset" not in part
    assert part["sentence"] == 'No series for "ODA per capita" is in the form it asks for.'


@pytest.mark.parametrize(
    ("measure", "ratio", "total_held"),
    [("health aid", "official development assistance", True), ("health ODA", "ODA", False)],
)
def test_a_filter_no_ratio_carries_offers_the_total_that_does(
    health_client, measure, ratio, total_held
) -> None:
    """DAC2a, the one dataset with ODA per person, has no sector, so the health question is
    offered the health total, and no nearest series is named. The sentence names the measure
    DAC2a states per person, in the question's word where it has one. The fixture's health
    flow is no ODA, so "health ODA" has no total to offer."""
    part = _answer(
        health_client, _ask(f"{measure} per person", {"text": "Sweden", "role": "provider"})
    )
    assert part["refusal"]["code"] == "denominator_not_available"
    assert "dataset" not in part
    said = f'No "{ratio}" figure per person is held by sector.'
    if not total_held:
        assert part["sentence"].endswith(said)
        assert "alternatives" not in part["refusal"]
        return
    assert part["sentence"].endswith(f'{said} Total "{measure}" from Sweden is held.')
    (total,) = part["refusal"]["alternatives"]
    assert total["label"] == f"Total {measure} from Sweden"
    assert total["ask"]["parts"][0]["text"] == measure
    assert "quantity" not in total["ask"]["parts"][0]


@pytest.mark.parametrize("stated", [False, True], ids=["bare", "from-south-korea"])
def test_a_party_on_both_sides_is_offered_as_the_recipient_too(client, monkeypatch, stated) -> None:
    """The reader reads bare "South Korea" as the provider, no word of the question saying so.
    A question that says "from" is offered no other side."""
    read = phase_rank_bind._other_party_ratio

    def inferred(state, shape):
        for name, roles in state.entity_roles.items():
            state.entity_roles[name] = [dataclasses.replace(r, stated=stated) for r in roles]
        return read(state, shape)

    monkeypatch.setattr(phase_rank_bind, "_other_party_ratio", inferred)
    asked = _ask("ODA per capita", {"text": "South Korea", "role": "provider"})
    part = _answer(client, asked)
    steps = {a["label"]: a["ask"] for a in part["refusal"]["alternatives"]}
    received = steps.pop("ODA per capita to South Korea", None)
    assert list(steps) == [
        "ODA per capita from South Korea, for each recipient",
        "Total ODA from South Korea",
    ]
    assert (received is None) is stated
    assert ("it covers South Korea as a recipient" in part["sentence"]) is not stated
    if received is not None:
        assert _served(client, received)[:2] == ("Count_Person", {"destination": [_KOR]})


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
        "The data held is per head of the recipient's population, not Sweden's. "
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


def test_a_refusal_of_an_elected_reading_keeps_its_dataset(client, monkeypatch) -> None:
    """A read that refuses the whole request once the bindings are final leaves the part an
    elected reading, unlike a refusal that names the nearest one."""

    async def refusing(state):
        raise DefaultScopeIndexSourcedError("scope")

    phases = [
        refusing if phase.__name__ == "_phase_materialise" else phase for phase in pipeline._PHASES
    ]
    monkeypatch.setattr(pipeline, "_PHASES", tuple(phases))
    monkeypatch.setattr(pipeline, "refusal_terms", lambda *_: ("unmet",))
    asked = _ask("ODA per capita", {"text": "Kenya", "role": "recipient"})
    engine = _part(client, asked)["no_data"]
    assert (engine["reason"], engine["elected_count"]) == ("qualifier_not_bound", 1)
    assert _answer(client, asked)["dataset"]["id"] == engine["flagged_match"]["spec_id"]


def test_a_step_with_no_figures_in_the_years_asked_is_not_offered(client) -> None:
    asked = _ask("ODA per capita", {"text": "Sweden", "role": "provider"})
    asked["parts"][0]["time"] = "1975"
    part = _answer(client, asked)
    assert part["refusal"]["code"] == "denominator_not_available"
    assert "alternatives" not in part["refusal"]
    assert "is held too" not in part["sentence"]


def test_a_unit_that_repeats_the_ratio_keeps_its_currency_in_each_step(client) -> None:
    asked = _ask("ODA per capita", {"text": "Sweden", "role": "provider"})
    asked["parts"][0]["unit"] = "USD per person"
    offered = _answer(client, asked)["refusal"]["alternatives"]
    assert [step["ask"]["parts"][0]["unit"] for step in offered] == ["USD", "USD"]


def test_the_ratio_offered_names_whose_population_it_divides_by(client) -> None:
    refused = _answer(client, _ask("ODA per capita", {"text": "Sweden", "role": "provider"}))
    offered = refused["refusal"]["alternatives"][0]
    assert (
        "per head of the recipient's population"
        in _part(client, offered["ask"])["spec"]["resolved"]["rendered_sentence"]
    )


def test_the_refusal_rests_on_the_declared_base(client, monkeypatch) -> None:
    """With no declared base the same question answers from the same series."""
    datasets = get_index().datasets
    dac2a = "provenance/OECDDAC2A"
    monkeypatch.setitem(datasets, dac2a, dataclasses.replace(datasets[dac2a], ratio_base_axis=None))

    asked = _ask("ODA per capita", {"text": "Sweden", "role": "provider"})
    assert _served(client, asked)[0] == "Count_Person"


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


def _part(client: TestClient, body: dict) -> dict:
    """The one engine part `body` is answered with."""
    request = request_map.to_resolve_request(body)
    response = client.post(
        "/api/search/resolve", json={"input": request.input.model_dump(mode="json")}
    )
    (part,) = response.json()["parts"]
    return part


def _served(client: TestClient, body: dict) -> tuple[str | None, dict, list[str] | None]:
    """The denominator the definite engine answer to `body` divides by, the entities it
    binds, and the sides it lists member by member."""
    part = _part(client, body)
    assert part["status"] == "definite", part
    identity = part["spec"]["definition"]["identity"]
    denominator = part["spec"]["resolved"]["shape"].get("measurement_denominator") or {}
    return denominator.get("ref"), identity["entities"], identity.get("open_roles")


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Sweden gives to Kenya and South Korea and receives nothing, and South Korea gives to
    Kenya, in DAC2a's total and per-person ODA."""
    series = (_PER_CAPITA, _TOTAL)
    flows = [(_SWE, _KEN), (_SWE, _KOR), (_KOR, _KEN)]
    rows = [(sv, f"f_{sv}", *flow, _YEARS) for sv in series for flow in flows]
    return _client(monkeypatch, series, rows, ShapeZeroLLM())


@pytest.fixture
def health_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """CRS holds Sweden's health flows to Kenya, and no dataset holds them per person."""
    return _client(
        monkeypatch, (_HEALTH,), [(_HEALTH, "f_health", _SWE, _KEN, _YEARS)], _NearestLLM()
    )


def _client(monkeypatch, series, rows, llm) -> TestClient:
    patch_coverage(monkeypatch, rows, role_names=dict.fromkeys(series, _FLOW))
    texts = (
        "ODA per capita",
        "ODA",
        "aid per person",
        "health aid per person",
        "health aid",
        "health ODA per person",
    )
    graph = FakeGraph(
        nodes={
            _SWE: {"label": "Sweden", "type": "Country"},
            _KEN: {"label": "Kenya", "type": "Country"},
            _KOR: {"label": "South Korea", "type": "Country"},
            **{sv: _node(sv) for sv in series},
        },
        detect={
            text: {"svs": list(series), "cosine_scores": [0.9, 0.85][: len(series)]}
            for text in texts
        },
        resolve={"Sweden": _SWE, "Kenya": _KEN, "South Korea": _KOR},
        obs={},
    )
    app = search_app(graph=graph, resolver=make_resolver(graph), llm=llm, sdmx=FakeSdmxClient())
    return TestClient(app, raise_server_exceptions=False)
