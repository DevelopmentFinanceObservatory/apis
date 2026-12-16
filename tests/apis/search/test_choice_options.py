"""A refusal that asks for a choice lists one ready request per choice
(`NoData.options`), and each request posted back unchanged through the parsed door does
not refuse with the same reason again.

Every round trip runs the composed search app in process over offline doubles. The
"fertility rate"/"Kenya" texts match the recorded LLM fixtures. The role-bearing cases
elect their one shape through a scripted bind."""

from __future__ import annotations

import asyncio
import contextlib
import time
from contextlib import nullcontext as _no_catalogue

import pytest
from fastapi.testclient import TestClient

import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service_module
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    ParsedPart,
    ResubmitPlaceholderEntry,
)
from dfo_apis.search.reading.model_reads.extract import Extraction
from dfo_apis.search.reading.model_reads.extracted import ExtractedEntity
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.records.events import DoneEvent
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_apis.search.runtime.budgets.concurrency import scoped_concurrency
from dfo_apis.search.runtime.config import SEARCH_MAX_PARTS
from dfo_apis.search.service.entry import dataset_resubmit, placeholder_replay
from dfo_apis.search.service.entry.params import EntryParams
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import ProvenanceRow, SourceRef
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import materialise_double_from_obs, with_member_arcs
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.apis.search.support._search_app import search_app
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    fake_catalogue_service,
)
from tests.fixtures import FakeGraph, FakeLLM, _load_json, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


FERTILITY = "fertility rate"
COD = "country/COD"
COG = "country/COG"
_FERTILITY_SV = "FertilityRate_Person_Female"
FLOW_SV = "TESTFIXTURE/ChoiceOptions/Flow"
_PLACES = {
    "Norway": "country/NOR",
    "Kenya": "country/KEN",
    "Uganda": "country/UGA",
    "Rwanda": "country/RWA",
    "European Union": "EuropeanUnion",
}

# A flow StatVar declaring a creditor and a debtor role.
FLOW_NODE = {
    "label": "Test flow",
    "arcs": {
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "observationProperties": {"nodes": [{"dcid": "creditor"}, {"dcid": "debtor"}]},
    },
}


class ShapeZeroLLM:
    """Elects shape 0 with no bindings, for the unrecorded role-bearing fixture."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0), None


class _ExtractionLLM(ShapeZeroLLM):
    """Reads every query as `variable` over `entities`, and elects shape 0 with no
    bindings."""

    def __init__(self, variable: str, *entities: ExtractedEntity) -> None:
        self.variable = variable
        self.entities = list(entities)

    async def generate_structured(self, *, prompt, system, schema):
        if schema is Extraction:
            extraction = Extraction(
                kind="resolution", variables=[self.variable], entities=self.entities
            )
            return extraction, None
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


def _congo_extraction_llm(span: str) -> _ExtractionLLM:
    """Reads every query as the fertility rate of the Democratic Republic of the Congo,
    named in the query by `span`."""
    return _ExtractionLLM(
        FERTILITY, ExtractedEntity(text="Democratic Republic of the Congo", span=span)
    )


def fertility_client(llm: FakeLLM | ShapeZeroLLM | None = None) -> TestClient:
    obs = {
        **_load_json("graph_obs.json"),
        f"FertilityRate_Person_Female|{COD}": [
            {"earliestDate": "1960", "latestDate": "2023", "obsCount": 64}
        ],
    }
    graph = FakeGraph(obs=obs)
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {key: facets for key, facets in obs.items() if key.startswith(_FERTILITY_SV)}
    )
    return TestClient(
        search_app(
            graph=graph,
            resolver=make_resolver(graph),
            llm=llm or FakeLLM(),
            sdmx=FakeSdmxClient(),
            # The member arcs serve the mint's walk, which elects a resubmitted
            # identity's members.
            materialise_graph=with_member_arcs(materialise_graph, graph),
            materialise_sdmx=materialise_sdmx,
        ),
        raise_server_exceptions=False,
    )


def _flow_client() -> TestClient:
    """A flow StatVar declaring a creditor and a debtor role, over four countries and the
    European Union."""
    graph = FakeGraph(
        nodes={
            **{dcid: {"label": name, "type": "Country"} for name, dcid in _PLACES.items()},
            FLOW_SV: FLOW_NODE,
        },
        detect={
            text: {"svs": [FLOW_SV], "cosine_scores": [0.9]} for text in ("aid", "aid to Norway")
        },
        resolve=dict(_PLACES),
        obs={},
    )
    return choice_client(graph, ShapeZeroLLM())


def choice_client(graph: FakeGraph, llm: ShapeZeroLLM) -> TestClient:
    return TestClient(
        search_app(graph=graph, resolver=make_resolver(graph), llm=llm, sdmx=FakeSdmxClient()),
        raise_server_exceptions=False,
    )


def _no_data(client: TestClient, part: dict) -> dict:
    """The no_data of the one part `part` answers, posted through the parsed door."""
    response = client.post(
        "/api/search/resolve", json={"input": {"kind": "parsed", "parts": [part]}}
    )
    assert response.status_code == 200, response.text
    (answered,) = response.json()["parts"]
    return answered.get("no_data") or {}


def _asked(no_data: dict) -> set[str]:
    """The request words a refusal asks the caller to choose or correct."""
    groups = [*(no_data.get("ambiguous_sources") or ()), *(no_data.get("ambiguous_entities") or ())]
    return {
        *(group["text"] for group in groups),
        *(no_data.get("entity_terms") or ()),
        *(no_data.get("source_terms") or ()),
    }


def _assert_options_settle(client: TestClient, no_data: dict) -> None:
    """Each option's request, posted unchanged, is accepted and settles the choice. The
    part answers, or refuses without asking about the option's words again. A part has one
    unit text, so a currency choice settles when the answer offers no currencies."""
    for option in no_data["options"]:
        response = client.post("/api/search/resolve", json={"input": option["data_query"]})
        assert response.status_code == 200, (option["label"], response.text)
        (answered,) = response.json()["parts"]
        again = answered.get("no_data") or {}
        assert not set(option["mentions"]) & _asked(again), (option["label"], again)
        assert not (no_data.get("unit_alternatives") and again.get("unit_alternatives")), (
            option["label"],
            again,
        )


def test_an_ambiguous_entity_offers_each_candidate_and_each_option_resolves_it():
    client = fertility_client()

    no_data = _no_data(client, {"variable_text": FERTILITY, "entities": [{"text": "Congo"}]})

    assert no_data["reason"] == "entity_ambiguous"
    (group,) = no_data["ambiguous_entities"]
    assert [(o["mentions"], o["label"]) for o in no_data["options"]] == [
        (["Congo"], candidate["label"]) for candidate in group["candidates"]
    ]
    assert [o["data_query"]["parts"][0]["entities"] for o in no_data["options"]] == [
        [{"text": "Congo", "dcid": candidate["ref"]}] for candidate in group["candidates"]
    ]
    _assert_options_settle(client, no_data)


def _raw_part(client: TestClient, query: str) -> dict:
    """The one part the raw-text door answers for `query`."""
    response = client.post(
        "/api/search/resolve", json={"input": {"kind": "raw_text", "query": query}}
    )
    assert response.status_code == 200, response.text
    (answered,) = response.json()["parts"]
    return answered


def test_a_name_the_query_words_leave_open_asks_its_choice_in_those_words():
    """The extraction names "Congo" the Democratic Republic of the Congo, but "Congo" names
    two countries, so the choice quotes the user's word. An option posts that word pinned
    to its candidate, and settles the part under it."""
    client = fertility_client(_congo_extraction_llm("Congo"))

    part = _raw_part(client, "fertility rate in Congo")

    no_data = part["no_data"]
    assert no_data["reason"] == "entity_ambiguous"
    assert no_data["entity_terms"] == ["Congo"]
    (group,) = no_data["ambiguous_entities"]
    assert group["text"] == "Congo"
    assert {c["ref"] for c in group["candidates"]} == {COD, COG}
    assert [o["mentions"] for o in no_data["options"]] == [["Congo"], ["Congo"]]
    assert [o["entity_choice"] for o in no_data["options"]] == [0, 0]
    assert [t.get("entity_choice") for t in part["sentence_plan"] if t["kind"] == "slot"] == [0]
    assert [e["text"] for e in part["restatement"]["entities"]] == ["Congo"]
    assert [o["data_query"]["parts"][0]["entities"] for o in no_data["options"]] == [
        [{"text": "Congo", "dcid": c["ref"]}] for c in group["candidates"]
    ]
    for option, candidate in zip(no_data["options"], group["candidates"], strict=True):
        response = client.post("/api/search/resolve", json={"input": option["data_query"]})
        (answered,) = response.json()["parts"]
        assert answered["restatement"]["entities"] == [{"text": "Congo", "dcid": candidate["ref"]}]
        assert answered["entity_refs"] == [{"text": "Congo", "refs": [candidate["ref"]]}]
    _assert_options_settle(client, no_data)


@pytest.mark.parametrize(
    ("name", "span", "query", "asked"),
    [
        ("Congo", "congo", "fertility rate in congo", "Congo"),
        ("Democratic Republic of the Congo", "congo", "fertility rate in congo", "congo"),
        ("Congo", "Kongo", "fertility rate in Congo", "Congo"),
    ],
    ids=["case only", "lower-case span", "ungrounded span"],
)
def test_a_choice_quotes_the_words_its_rows_post(name, span, query, asked):
    """The refusal quotes the words its resolution read, the extracted name where the span
    differs from it only in case or is not in the query, and its restatement row posts
    those words, so posting the restatement back asks the same choice."""
    client = fertility_client(_ExtractionLLM(FERTILITY, ExtractedEntity(text=name, span=span)))

    part = _raw_part(client, query)

    no_data = part["no_data"]
    (group,) = no_data["ambiguous_entities"]
    assert group["text"] == asked
    assert no_data["entity_terms"] == [asked]
    assert [e["text"] for e in part["restatement"]["entities"]] == [asked]
    assert [o["mentions"] for o in no_data["options"]] == [[asked]] * 2
    again = _no_data(client, part["restatement"])
    assert again["ambiguous_entities"] == no_data["ambiguous_entities"]
    _assert_options_settle(client, no_data)


def test_an_ambiguous_name_beside_an_unresolved_one_is_quoted_in_the_users_word():
    """ "Narnia" names no place, so the part refuses entity_not_resolved, and the refusal
    quotes "Congo" as the user wrote it."""
    llm = _ExtractionLLM(
        FERTILITY,
        ExtractedEntity(text="Democratic Republic of the Congo", span="Congo"),
        ExtractedEntity(text="Narnia"),
    )
    client = fertility_client(llm)

    part = _raw_part(client, "fertility rate in Congo and Narnia")

    no_data = part["no_data"]
    assert no_data["reason"] == "entity_not_resolved"
    assert no_data["entity_terms"] == ["Congo", "Narnia"]
    assert no_data["ambiguous_entities"] == []


_DRC = "Democratic Republic of the Congo"
_ROC = "Republic of the Congo"
_IBRD = "InternationalBankForReconstructionAndDevelopment"
_IDA = "InternationalDevelopmentAssociation"
# "World Bank" names both of its lending arms.
_WORLD_BANK = ExtractedEntity(text="World Bank", span="World Bank")


def _congo_flow_client(*entities: ExtractedEntity) -> TestClient:
    """A flow StatVar over the two Congos and the World Bank's two lending arms, with
    every query read as aid over `entities`."""
    graph = FakeGraph(
        nodes={
            COD: {"label": _DRC, "type": "Country"},
            COG: {"label": _ROC, "type": "Country"},
            _IBRD: {
                "label": "International Bank for Reconstruction and Development",
                "type": "Organization",
            },
            _IDA: {"label": "International Development Association", "type": "Organization"},
            FLOW_SV: FLOW_NODE,
        },
        detect={"aid": {"svs": [FLOW_SV], "cosine_scores": [0.9]}},
        obs={},
    )
    return choice_client(graph, _ExtractionLLM("aid", *entities))


def _congo_to_congo(*extra: ExtractedEntity) -> tuple[TestClient, dict]:
    """The part "aid from Congo to Congo" answers, read as the Democratic Republic of the
    Congo to the Republic of the Congo, beside `extra`, and its client."""
    client = _congo_flow_client(
        ExtractedEntity(text=_DRC, span="Congo", role="source", cue="from"),
        ExtractedEntity(text=_ROC, span="Congo", role="recipient", cue="to"),
        *extra,
    )
    query = "aid from Congo to Congo" + (" by the World Bank" if extra else "")
    return client, _raw_part(client, query)


def _posted(option: dict) -> list[dict]:
    """The entity rows an option posts."""
    return option["data_query"]["parts"][0]["entities"]


def _congo_rows(rows: list[dict]) -> list[tuple[str, str | None, str | None]]:
    """The words, name and direction of each Congo row of `rows`."""
    return [
        (row["text"], row.get("name"), row.get("role_text"))
        for row in rows
        if row["text"] == "Congo"
    ]


def test_two_names_written_alike_ask_each_choice_apart():
    """ "Congo" names two countries, and the extraction reads "aid from Congo to Congo" as
    the Democratic Republic of the Congo to the Republic of the Congo. Each end is asked
    apart in the user's word, and each row posts that word under its own name. An option
    settles its own end and asks the other again, and an option of that settles the
    part."""
    client, part = _congo_to_congo()

    no_data = part["no_data"]
    assert no_data["reason"] == "entity_ambiguous"
    assert no_data["entity_terms"] == ["Congo", "Congo"]
    assert [
        (group["text"], {c["ref"] for c in group["candidates"]})
        for group in no_data["ambiguous_entities"]
    ] == [("Congo", {COD, COG})] * 2
    assert [o["mentions"] for o in no_data["options"]] == [["Congo"]] * 4
    ends = [("Congo", _DRC, "from"), ("Congo", _ROC, "to")]
    assert _congo_rows(part["restatement"]["entities"]) == ends
    assert [_pins(o) for o in no_data["options"]] == [
        [("from", COD), ("to", None)],
        [("from", COG), ("to", None)],
        [("from", None), ("to", COD)],
        [("from", None), ("to", COG)],
    ]
    # Each slot and each option names its own group, so a menu per group pins one end.
    assert [
        (token["text"], token.get("role"), token.get("entity_choice"))
        for token in part["sentence_plan"]
        if token["kind"] == "slot"
    ] == [("Congo", "origin", 0), ("Congo", "destination", 1)]
    menus: dict[int, list] = {}
    for option in no_data["options"]:
        menus.setdefault(option["entity_choice"], []).append(_pins(option))
    assert menus == {
        0: [[("from", COD), ("to", None)], [("from", COG), ("to", None)]],
        1: [[("from", None), ("to", COD)], [("from", None), ("to", COG)]],
    }
    for option in no_data["options"]:
        # The pinned end posts its words and the dcid alone, and the other keeps its name.
        assert [
            (text, None if dcid else name, role_text)
            for (text, name, role_text), (_, dcid) in zip(ends, _pins(option), strict=True)
        ] == _congo_rows(_posted(option))
        response = client.post("/api/search/resolve", json={"input": option["data_query"]})
        assert response.status_code == 200, response.text
        (answered,) = response.json()["parts"]
        again = answered["no_data"]
        assert [group["text"] for group in again["ambiguous_entities"]] == ["Congo"]
        # Each option of the end asked again pins that end alone, and the first pick holds.
        settled = {role: dcid for role, dcid in _pins(option) if dcid}
        assert [_pins(o) for o in again["options"]] == [
            [(role, settled.get(role, ref)) for role in ("from", "to")] for ref in (COD, COG)
        ]
        _assert_options_settle(client, again)


def test_one_name_on_both_ends_asks_each_choice_apart():
    """The live extraction names "Congo" twice, so one name holds both ends. Each end still
    asks its own choice, each option pins its own row alone, the restatement states both
    rows, and two picks bind each end to its own country."""
    client = _congo_flow_client(
        ExtractedEntity(text="Congo", role="source", cue="from"),
        ExtractedEntity(text="Congo", role="recipient", cue="to"),
    )

    part = _raw_part(client, "aid from Congo to Congo")

    no_data = part["no_data"]
    assert no_data["reason"] == "entity_ambiguous"
    assert no_data["entity_terms"] == ["Congo", "Congo"]
    assert [group["text"] for group in no_data["ambiguous_entities"]] == ["Congo", "Congo"]
    assert _congo_rows(part["restatement"]["entities"]) == [
        ("Congo", None, "from"),
        ("Congo", None, "to"),
    ]
    assert [(o["entity_choice"], _pins(o)) for o in no_data["options"]] == [
        (0, [("from", COD), ("to", None)]),
        (0, [("from", COG), ("to", None)]),
        (1, [("from", None), ("to", COD)]),
        (1, [("from", None), ("to", COG)]),
    ]
    for option in no_data["options"]:
        answered = client.post("/api/search/resolve", json={"input": option["data_query"]})
        assert answered.status_code == 200, answered.text
        again = answered.json()["parts"][0]["no_data"]
        assert [group["text"] for group in again["ambiguous_entities"]] == ["Congo"]
        _assert_options_settle(client, again)

    again = _no_data(client, no_data["options"][0]["data_query"]["parts"][0])
    (chosen,) = [o for o in again["options"] if _pins(o) == [("from", COD), ("to", COG)]]
    settled = client.post("/api/search/resolve", json={"input": chosen["data_query"]})
    assert settled.status_code == 200, settled.text
    (answered,) = settled.json()["parts"]
    assert not answered.get("no_data", {}).get("ambiguous_entities")
    assert answered["entity_refs"] == [
        {"text": "Congo", "refs": [COD]},
        {"text": "Congo", "refs": [COG]},
    ]


def test_a_candidate_named_by_another_row_s_words_is_pinned_apart_from_it():
    """The destination posts the candidate label "Congo [Republic]" pinned to the Republic,
    and the origin "Congo" is asked. Every option answers, and the Republic option pins
    both ends to the Republic without posting one entity under two texts."""
    client = _congo_flow_client()

    no_data = _no_data(
        client,
        {
            "variable_text": "aid",
            "entities": [
                {"text": "Congo", "role_text": "from"},
                {"text": "Congo [Republic]", "role_text": "to", "dcid": COG},
            ],
        },
    )

    assert no_data["reason"] == "entity_ambiguous"
    for option in no_data["options"]:
        response = client.post("/api/search/resolve", json={"input": option["data_query"]})
        assert response.status_code == 200, (option["label"], response.text)
    (republic,) = [o for o in no_data["options"] if o["label"] == "Congo [Republic]"]
    assert _pins(republic) == [("from", COG), ("to", COG)]


def test_the_restatement_of_two_names_written_alike_asks_each_choice_again():
    """Posted back, the restatement of "aid from Congo to Congo" asks each end apart."""
    client, part = _congo_to_congo()

    again = _no_data(client, part["restatement"])

    assert again["reason"] == "entity_ambiguous"
    assert [group["text"] for group in again["ambiguous_entities"]] == ["Congo", "Congo"]
    assert [_pins(o) for o in again["options"]] == [_pins(o) for o in part["no_data"]["options"]]


def test_choosing_another_entity_keeps_two_names_written_alike_apart():
    """Choosing the World Bank's lender in "aid from Congo to Congo by the World Bank"
    posts both Congo rows under their names, so the next refusal asks each end apart and
    each of its options pins its own end alone."""
    client, part = _congo_to_congo(_WORLD_BANK)

    options = part["no_data"]["options"]
    (bank_option, _) = [o for o in options if o["mentions"] == ["World Bank"]]
    assert _congo_rows(_posted(bank_option)) == [
        ("Congo", _DRC, "from"),
        ("Congo", _ROC, "to"),
    ]

    again = _no_data(client, bank_option["data_query"]["parts"][0])

    assert again["reason"] == "entity_ambiguous"
    assert [group["text"] for group in again["ambiguous_entities"]] == ["Congo", "Congo"]
    assert [_pins(o) for o in again["options"]] == [
        [("from", ref), ("to", None), (None, _IBRD)] for ref in (COD, COG)
    ] + [[("from", None), ("to", ref), (None, _IBRD)] for ref in (COD, COG)]


def test_choosing_another_entity_keeps_a_name_its_words_leave_open_ambiguous():
    """The extraction names "Congolese" Congo, which names two countries, and "Congolese"
    alone names none. Choosing the World Bank's lender posts the Congo row in the user's
    word under its name, so the next refusal asks the Congo choice again."""
    client = _congo_flow_client(
        ExtractedEntity(text="World Bank", span="World Bank", role="source", cue="from"),
        ExtractedEntity(text="Congo", span="Congolese", role="recipient", cue="to"),
    )
    part = _raw_part(client, "aid from the World Bank to Congolese")

    options = part["no_data"]["options"]
    (bank_option, _) = [o for o in options if o["mentions"] == ["World Bank"]]
    (_, congo) = _posted(bank_option)
    assert congo == {"text": "Congolese", "name": "Congo", "role_text": "to"}

    again = _no_data(client, bank_option["data_query"]["parts"][0])

    assert again["reason"] == "entity_ambiguous"
    assert [group["text"] for group in again["ambiguous_entities"]] == ["Congolese"]
    assert [_pins(o) for o in again["options"]] == [
        [("from", _IBRD), ("to", ref)] for ref in (COD, COG)
    ]


def _pins(option: dict) -> list[tuple[str | None, str | None]]:
    """The direction and pinned dcid of each entity row an option posts."""
    return [
        (row.get("role_text"), row.get("dcid"))
        for row in option["data_query"]["parts"][0]["entities"]
    ]


def test_a_name_the_query_words_settle_keeps_its_name():
    """ "DR Congo" names one country, so the part answers under the extraction's name."""
    client = fertility_client(_congo_extraction_llm("DR Congo"))

    part = _raw_part(client, "fertility rate in DR Congo")

    assert part["status"] == "definite"
    assert part["restatement"]["entities"] == [{"text": "Democratic Republic of the Congo"}]
    assert part["entity_refs"] == [{"text": "Democratic Republic of the Congo", "refs": [COD]}]


def test_an_ambiguous_source_offers_each_candidate_and_each_option_resolves_it(
    monkeypatch: pytest.MonkeyPatch,
):
    """Two publishers' tables share one name, so the name refuses source_ambiguous."""
    words = "Shared Tables"
    rows = [
        ProvenanceRow(
            id=f"dc/base/{publisher}Tables",
            data_commons=DFO,
            source=SourceRef(ref=f"dc/s/{publisher}", label=publisher),
            name=words,
            url="https://example.org",
        )
        for publisher in ("Alpha", "Beta")
    ]
    service = fake_catalogue_service(FakeCatalogue(provenances={row.id: row for row in rows}))
    with catalogue_service_module.singleton.poisoned_for_test(service):
        # A scoped answer reaches bind with a frame no recorded fixture holds.
        client = fertility_client(ShapeZeroLLM())
        no_data = _no_data(
            client,
            {
                "variable_text": FERTILITY,
                "entities": [{"text": "Kenya"}],
                "sources": [{"text": words}],
            },
        )

        assert no_data["reason"] == "source_ambiguous"
        (group,) = no_data["ambiguous_sources"]
        assert [
            (o["mentions"], o["data_query"]["parts"][0]["sources"]) for o in no_data["options"]
        ] == [
            ([words], [{"text": words, "ref": candidate["ref"], "polarity": "include"}])
            for candidate in group["candidates"]
        ]
        _assert_options_settle(client, no_data)


@pytest.mark.parametrize("excluded_kind", ["provenance", "source"])
def test_source_choices_omit_a_candidate_removed_by_existing_exclusions(excluded_kind):
    words = "Shared Tables"
    rows = [
        ProvenanceRow(
            id=f"dc/base/{publisher}Tables",
            data_commons=DFO,
            source=SourceRef(ref=f"dc/s/{publisher}", label=publisher),
            name=words,
            url="https://example.org",
        )
        for publisher in ("Alpha", "Beta")
    ]
    excluded = rows[0].id if excluded_kind == "provenance" else rows[0].source.ref
    service = fake_catalogue_service(FakeCatalogue(provenances={row.id: row for row in rows}))
    with catalogue_service_module.singleton.poisoned_for_test(service):
        client = fertility_client(ShapeZeroLLM())
        no_data = _no_data(
            client,
            {
                "variable_text": FERTILITY,
                "entities": [{"text": "Kenya"}],
                "sources": [{"text": words}, {"ref": excluded, "polarity": "exclude"}],
            },
        )
        assert no_data["reason"] == "source_ambiguous"
        (option,) = no_data["options"]
        assert option["data_query"]["parts"][0]["sources"] == [
            {"text": words, "ref": rows[1].id, "polarity": "include"},
            {"ref": excluded, "polarity": "exclude"},
        ]
        _assert_options_settle(client, no_data)


def test_a_source_wording_both_included_and_excluded_is_refused():
    """Every reading of the wording includes and excludes one candidate, so no choice can
    leave the part a source: the request is refused at the excluded mention."""
    words = "Shared Tables"
    rows = [
        ProvenanceRow(
            id=f"dc/base/{publisher}Tables",
            data_commons=DFO,
            source=SourceRef(ref=f"dc/s/{publisher}", label=publisher),
            name=words,
            url="https://example.org",
        )
        for publisher in ("Alpha", "Beta")
    ]
    service = fake_catalogue_service(FakeCatalogue(provenances={row.id: row for row in rows}))
    with catalogue_service_module.singleton.poisoned_for_test(service):
        response = fertility_client(ShapeZeroLLM()).post(
            "/api/search/resolve",
            json={
                "input": {
                    "kind": "parsed",
                    "parts": [
                        {
                            "variable_text": FERTILITY,
                            "entities": [{"text": "Kenya"}],
                            "sources": [
                                {"text": words, "polarity": "include"},
                                {"text": words, "polarity": "exclude"},
                            ],
                        }
                    ],
                }
            },
        )
    assert response.status_code == 400, response.text
    problem = response.json()
    assert (problem["code"], problem["pointer"]) == ("request_invalid", "/input/parts/0/sources/1")


def test_a_contradiction_over_two_source_wordings_is_refused_once_one_is_chosen():
    """Each wording is both included and excluded, so every pair of choices empties the
    scope. Each reading of the first wording leaves the second ambiguous, so the part
    answers source_ambiguous. Once the first is chosen, every reading of the second
    empties the scope and the request is refused at its excluded mention."""
    rows = [
        ProvenanceRow(
            id=f"dc/base/{publisher}{words.replace(' ', '')}",
            data_commons=DFO,
            source=SourceRef(ref=f"dc/s/{publisher}", label=publisher),
            name=words,
            url="https://example.org",
        )
        for words, publishers in (
            ("Shared Tables", ("Alpha", "Beta")),
            ("Joint Ledgers", ("Gamma", "Delta")),
        )
        for publisher in publishers
    ]
    part = {
        "variable_text": FERTILITY,
        "entities": [{"text": "Kenya"}],
        "sources": [
            {"text": "Shared Tables", "polarity": "include"},
            {"text": "Shared Tables", "polarity": "exclude"},
            {"text": "Joint Ledgers", "polarity": "include"},
            {"text": "Joint Ledgers", "polarity": "exclude"},
        ],
    }
    service = fake_catalogue_service(FakeCatalogue(provenances={row.id: row for row in rows}))
    with catalogue_service_module.singleton.poisoned_for_test(service):
        client = fertility_client(ShapeZeroLLM())
        no_data = _no_data(client, part)
        assert no_data["reason"] == "source_ambiguous"
        assert {group["text"] for group in no_data["ambiguous_sources"]} == {
            "Shared Tables",
            "Joint Ledgers",
        }
        chosen = [
            {**mention, "ref": rows[0].id} if mention["text"] == "Shared Tables" else mention
            for mention in part["sources"]
        ]
        response = client.post(
            "/api/search/resolve",
            json={"input": {"kind": "parsed", "parts": [{**part, "sources": chosen}]}},
        )
    assert response.status_code == 400, response.text
    problem = response.json()
    assert (problem["code"], problem["pointer"]) == ("request_invalid", "/input/parts/0/sources/3")


@pytest.mark.parametrize(
    ("unit_text", "posted"),
    [
        ("kwachas", ["MWK", "ZMW"]),
        ("constant 2015 kwachas", ["constant 2015 MWK", "constant 2015 ZMW"]),
    ],
    ids=["bare", "beside-a-basis"],
)
def test_an_ambiguous_currency_offers_each_alternative_and_each_option_binds_it(unit_text, posted):
    client = fertility_client()

    no_data = _no_data(
        client,
        {"variable_text": FERTILITY, "entities": [{"text": "Kenya"}], "unit_text": unit_text},
    )

    assert no_data["reason"] == "unit_not_resolved"
    assert [o["label"] for o in no_data["options"]] == [
        alternative["label"] for alternative in no_data["unit_alternatives"]
    ]
    assert [o["data_query"]["parts"][0]["unit_text"] for o in no_data["options"]] == posted
    assert {tuple(o["mentions"]) for o in no_data["options"]} == {(unit_text,)}
    _assert_options_settle(client, no_data)


def _resubmitted(client: TestClient, request: dict) -> list[dict]:
    """The parts a dataset_resubmit `request` answers."""
    response = client.post("/api/search/resolve", json={"input": request})
    assert response.status_code == 200, response.text
    return response.json()["parts"]


@pytest.mark.parametrize(
    "asked",
    [
        {"variable_text": FERTILITY, "entities": [{"text": "Congo"}]},
        {"variable_text": FERTILITY, "entities": [{"text": "Kenya"}], "unit_text": "kwachas"},
    ],
    ids=["entity", "currency"],
)
@pytest.mark.parametrize("sibling_posts", ["entry", "source"])
def test_a_choice_stays_open_beside_a_siblings_entry(asked, sibling_posts):
    """A part that asks for a choice keeps its options when another part's entry or one of
    its source requests posts it beside them, and each option chosen there settles it."""
    client = fertility_client()
    response = client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "parsed",
                "parts": [asked, {"variable_text": FERTILITY, "entities": [{"text": "Kenya"}]}],
            }
        },
    )
    assert response.status_code == 200, response.text
    choosing, sibling = response.json()["parts"]
    options = choosing["no_data"]["options"]
    assert len(options) == 2
    if sibling_posts == "entry":
        request = {"kind": "dataset_resubmit", "entries": [choosing["entry"], sibling["entry"]]}
    else:
        request = next(row["request"] for row in sibling["sources"] if "request" in row)
        assert request["entries"][0] == choosing["entry"]

    rebuilt, kept = _resubmitted(client, request)
    assert kept["status"] == "definite"

    assert rebuilt["no_data"]["reason"] == choosing["no_data"]["reason"]
    assert rebuilt["no_data"]["options"] == options
    for option in rebuilt["no_data"]["options"]:
        (chosen,) = option["data_query"]["parts"]
        entries = [{"entry_kind": "parsed", "part": chosen}, request["entries"][1]]
        answered, _ = _resubmitted(client, {"kind": "dataset_resubmit", "entries": entries})
        again = answered.get("no_data") or {}
        assert not set(option["mentions"]) & _asked(again), (option["label"], again)
        assert not again.get("unit_alternatives"), (option["label"], again)


# What a placeholder restates as a stub (C138): the outcome's own payload and the sentence
# rendered from it, the timing of the rebuild, and the refs of rows the region bound.
_STUB_FIELDS = frozenset(
    {"no_data", "unsupported", "rendered_sentence", "sentence_plan", "timing_ms", "entity_refs"}
)


def _refused_alone(asked: dict) -> tuple[dict, dict]:
    """The one part the parsed door answers for `asked`, and that part rebuilt from its
    entry posted alone."""
    client = fertility_client()
    response = client.post(
        "/api/search/resolve", json={"input": {"kind": "parsed", "parts": [asked]}}
    )
    assert response.status_code == 200, response.text
    (part,) = response.json()["parts"]
    assert part["entry"]["entry_kind"] == "placeholder"
    (rebuilt,) = _resubmitted(client, {"kind": "dataset_resubmit", "entries": [part["entry"]]})
    return part, rebuilt


@pytest.mark.parametrize(
    "asked",
    [
        {"variable_text": FERTILITY, "entities": [{"text": "Kenya"}], "source_code": "NOT.A.CODE"},
        {"variable_text": "number of unicorns", "entities": [{"text": "Kenya"}]},
    ],
    ids=["source-code-not-held", "variable-not-resolved"],
)
def test_a_read_decided_refusal_s_entry_rebuilds_it_exactly(asked):
    """A refusal the reads decided posts its form, and its entry posted alone rebuilds
    the part exactly, its timing aside: reason, terms, message, refs and entry."""
    part, rebuilt = _refused_alone(asked)
    assert "form" in part["entry"]

    def untimed(answered: dict) -> dict:
        return {key: value for key, value in answered.items() if key != "timing_ms"}

    assert untimed(rebuilt) == untimed(part)


@pytest.mark.parametrize(
    "asked",
    [{"variable_text": FERTILITY, "entities": [{"text": "Kenya"}], "unit_text": "per capita"}],
    ids=["unsupported-unit"],
)
def test_a_placeholder_entry_restates_its_part_with_its_restatement(asked):
    """A refused part whose placeholder carries no form, posted alone, comes back as its
    stub with the same status, reason or code, warnings and restatement, its source code
    and unit text included, so the part stays editable after a click on another part."""
    part, rebuilt = _refused_alone(asked)
    assert "form" not in part["entry"]

    def kept(answered: dict) -> dict:
        return {key: value for key, value in answered.items() if key not in _STUB_FIELDS}

    assert kept(rebuilt) == kept(part)
    assert rebuilt["restatement"] == part["restatement"]
    assert (rebuilt.get("no_data") or {}).get("reason") == (part.get("no_data") or {}).get("reason")
    assert (rebuilt.get("unsupported") or {}).get("code") == (part.get("unsupported") or {}).get(
        "code"
    )


def _entities(*names: str, role_text: str | None = None) -> list[dict]:
    return [
        {"text": name} if role_text is None else {"text": name, "role_text": role_text}
        for name in names
    ]


@pytest.mark.parametrize(
    ("entities", "open_roles", "labels"),
    [
        pytest.param(
            _entities("Norway", "Kenya"),
            None,
            ["Norway to Kenya", "Kenya to Norway"],
            id="two-untold",
        ),
        pytest.param(
            _entities("Norway", "Kenya", "Uganda"),
            None,
            [
                "Norway and Kenya to Uganda",
                "Norway and Uganda to Kenya",
                "Norway to Kenya and Uganda",
                "Kenya and Uganda to Norway",
                "Kenya to Norway and Uganda",
                "Uganda to Norway and Kenya",
            ],
            id="three-untold",
        ),
        pytest.param(
            _entities("Norway", "Kenya", "Uganda", "Rwanda"), None, [], id="four-past-the-cap"
        ),
        pytest.param(
            _entities("Kenya", "Uganda"),
            ["creditor"],
            ["To Kenya and Uganda"],
            id="open-axis-takes-no-place",
        ),
        pytest.param(
            [{"text": "Norway", "role_text": "from"}, {"text": "Kenya"}],
            None,
            ["Norway to Kenya"],
            id="one-untold-read-unknown",
        ),
    ],
)
def test_an_untold_direction_offers_each_reading_within_the_cap(entities, open_roles, labels):
    """The coverage index holds no row of the flow, so no direction is read empty."""
    client = _flow_client()
    part = {"variable_text": "aid", "entities": entities}
    if open_roles is not None:
        part["open_roles"] = open_roles

    no_data = _no_data(client, part)

    assert no_data["reason"] == "role_not_resolved"
    assert [o["label"] for o in no_data["options"]] == labels
    _assert_options_settle(client, no_data)


def test_an_untold_direction_read_empty_every_way_offers_nothing(
    monkeypatch: pytest.MonkeyPatch,
):
    """The coverage index holds the flow between Uganda and Rwanda only, so the one reading
    of Kenya is read and holds no data."""
    patch_coverage(
        monkeypatch,
        [(FLOW_SV, "f_flow", _PLACES["Uganda"], _PLACES["Rwanda"], [2020])],
        role_names={FLOW_SV: RoleNames(donor="creditor", recipient="debtor")},
    )
    client = _flow_client()

    no_data = _no_data(
        client,
        {
            "variable_text": "aid",
            "entities": [{"text": "Norway", "role_text": "from"}, {"text": "Kenya"}],
        },
    )

    assert no_data["reason"] == "role_not_resolved"
    assert no_data["options"] == []


def test_a_role_option_states_a_direction_for_every_untold_name():
    client = _flow_client()

    no_data = _no_data(client, {"variable_text": "aid", "entities": _entities("Norway", "Kenya")})

    assert [o["mentions"] for o in no_data["options"]] == [["Norway", "Kenya"]] * 2
    assert [o.get("entity_choice") for o in no_data["options"]] == [None, None]
    assert [o["data_query"]["parts"][0]["entities"] for o in no_data["options"]] == [
        [{"text": "Norway", "role_text": "from"}, {"text": "Kenya", "role_text": "to"}],
        [{"text": "Norway", "role_text": "to"}, {"text": "Kenya", "role_text": "from"}],
    ]


@pytest.mark.parametrize(
    ("entities", "names", "untold", "labels"),
    [
        pytest.param(
            [{"text": "KE", "dcid": "country/KEN"}, {"text": "Norway"}],
            ["KE", "Norway"],
            'Could not tell who is giving and who is receiving among "KE" and "Norway"',
            ["KE to Norway", "Norway to KE"],
            id="pinned-only-text",
        ),
        pytest.param(
            [{"text": "Kenya"}, {"text": "Norway"}, {"text": "KEN", "dcid": "country/KEN"}],
            ["Kenya", "Norway", "KEN"],
            'Could not tell who is giving and who is receiving among "Kenya" ("KEN") and "Norway"',
            ['Kenya ("KEN") to Norway', 'Norway to Kenya ("KEN")'],
            id="two-texts-of-one-set-apart",
        ),
        pytest.param(
            [
                {"text": "KE", "dcid": "country/KEN"},
                {"text": "Kenya"},
                {"text": "Norway", "role_text": "from"},
            ],
            ["KE", "Kenya"],
            'Could not tell whether "KE" ("Kenya") is giving or receiving',
            ['Norway to KE ("Kenya")'],
            id="one-set-named-twice",
        ),
        pytest.param(
            [
                {"text": "the union", "dcid": "EuropeanUnion"},
                {"text": "European Union"},
                {"text": "Kenya", "role_text": "to"},
            ],
            ["the union", "European Union"],
            'Could not tell whether "the union" ("European Union") is giving or receiving',
            ['the union ("European Union") to Kenya'],
            id="pinned-group-named-twice",
        ),
    ],
)
def test_a_role_refusal_names_every_untold_text_in_query_order(entities, names, untold, labels):
    """The options' mentions and the refusal's entity terms name the same request texts in
    query order, a pin's key included in place of its node's label. The message and the
    option labels name each untold place once, its further texts in parentheses."""
    client = _flow_client()

    no_data = _no_data(client, {"variable_text": "aid", "entities": entities})

    assert no_data["reason"] == "role_not_resolved"
    assert no_data["options"]
    assert [o["mentions"] for o in no_data["options"]] == [names] * len(no_data["options"])
    assert no_data["entity_terms"] == names
    assert no_data["message"].split(". ", 1)[0] == untold
    assert [o["label"] for o in no_data["options"]] == labels


def test_a_reading_its_own_wording_contradicts_is_not_offered():
    """ "aid to Norway" contradicts Norway as the creditor. The one reading that fills the
    creditor axis puts Norway back on it, which the parsed door refuses again, so the
    refusal offers nothing."""
    client = _flow_client()

    no_data = _no_data(
        client,
        {
            "variable_text": "aid to Norway",
            "entities": [
                {"text": "Norway", "role_text": "from"},
                {"text": "Kenya", "role_text": "to"},
            ],
        },
    )

    assert no_data["reason"] == "role_not_resolved"
    assert no_data["options"] == []


def test_an_untold_direction_tells_apart_two_places_written_alike():
    """ "Congo" and "Congo", pinned to the two countries, with no direction told. Each place
    keeps its own term, and the message and the option labels add each one's graph label.
    Every option answers."""
    client = _congo_flow_client()

    no_data = _no_data(
        client,
        {
            "variable_text": "aid",
            "entities": [
                {"text": "Congo", "dcid": COD},
                {"text": "Congo", "dcid": COG},
            ],
        },
    )

    assert no_data["reason"] == "role_not_resolved"
    assert no_data["entity_terms"] == ["Congo", "Congo"]
    assert [o["mentions"] for o in no_data["options"]] == [["Congo", "Congo"]] * 2
    assert [o["label"] for o in no_data["options"]] == [
        f'Congo ("{_DRC}") to Congo ("{_ROC}")',
        f'Congo ("{_ROC}") to Congo ("{_DRC}")',
    ]
    assert no_data["message"].split(". ", 1)[0] == (
        "Could not tell who is giving and who is receiving among "
        f'"Congo" ("{_DRC}") and "Congo" ("{_ROC}")'
    )
    for option in no_data["options"]:
        response = client.post("/api/search/resolve", json={"input": option["data_query"]})
        assert response.status_code == 200, (option["label"], response.text)


class _Closable:
    """Answers as `inner` until `closed`, then refuses every model call and counts it."""

    def __init__(self, inner: FakeLLM | ShapeZeroLLM) -> None:
        self.inner = inner
        self.closed = False
        self.calls = 0

    async def generate_structured(self, *, prompt, system, schema):
        if self.closed:
            self.calls += 1
            raise AssertionError(f"a model call after the first answer: {schema.__name__}")
        return await self.inner.generate_structured(prompt=prompt, system=system, schema=schema)


_KENYA_FERTILITY = {"variable_text": FERTILITY, "entities": [{"text": "Kenya"}]}
_SHARED_TABLES = "Shared Tables"


def _shared_tables_catalogue():
    """Two publishers' tables sharing one name, so the name refuses source_ambiguous."""
    rows = [
        ProvenanceRow(
            id=f"dc/base/{publisher}Tables",
            data_commons=DFO,
            source=SourceRef(ref=f"dc/s/{publisher}", label=publisher),
            name=_SHARED_TABLES,
            url="https://example.org",
        )
        for publisher in ("Alpha", "Beta")
    ]
    service = fake_catalogue_service(FakeCatalogue(provenances={row.id: row for row in rows}))
    return catalogue_service_module.singleton.poisoned_for_test(service)


def _flow_client_over(llm: _Closable) -> TestClient:
    """`_flow_client`'s graph answered through `llm`."""
    graph = FakeGraph(
        nodes={
            **{dcid: {"label": name, "type": "Country"} for name, dcid in _PLACES.items()},
            FLOW_SV: FLOW_NODE,
        },
        detect={
            text: {"svs": [FLOW_SV], "cosine_scores": [0.9]} for text in ("aid", "aid to Norway")
        },
        resolve=dict(_PLACES),
        obs={},
    )
    return choice_client(graph, llm)  # ty: ignore[invalid-argument-type]


# Each option kind's first answer: the client over a closable model, the request, and the
# fields a rebuilt part states afresh. A choice kind rebuilt from its posted facts binds no
# place, so it states no entity refs (C141a).
_CHOICE_CASES = {
    "entity-parsed": (
        lambda llm: fertility_client(llm),
        FakeLLM,
        {
            "kind": "parsed",
            "parts": [
                {"variable_text": FERTILITY, "entities": [{"text": "Congo"}]},
                _KENYA_FERTILITY,
            ],
        },
        "entity_ambiguous",
    ),
    "entity-raw-text": (
        lambda llm: fertility_client(llm),
        lambda: _congo_extraction_llm("Congo"),
        {"kind": "raw_text", "query": "fertility rate in Congo"},
        "entity_ambiguous",
    ),
    "currency-parsed": (
        lambda llm: fertility_client(llm),
        FakeLLM,
        {
            "kind": "parsed",
            "parts": [{**_KENYA_FERTILITY, "unit_text": "kwachas"}, _KENYA_FERTILITY],
        },
        "unit_not_resolved",
    ),
    "role-parsed": (
        _flow_client_over,
        ShapeZeroLLM,
        {
            "kind": "parsed",
            "parts": [
                {"variable_text": "aid", "entities": _entities("Norway", "Kenya")},
                {"variable_text": "aid", "entities": [{"text": "Kenya", "role_text": "to"}]},
            ],
        },
        "role_not_resolved",
    ),
    "role-raw-text": (
        _flow_client_over,
        lambda: _ExtractionLLM(
            "aid",
            ExtractedEntity(text="Norway", span="Norway"),
            ExtractedEntity(text="Kenya", span="Kenya"),
        ),
        {"kind": "raw_text", "query": "aid between Norway and Kenya"},
        "role_not_resolved",
    ),
    "source-parsed": (
        lambda llm: fertility_client(llm),
        ShapeZeroLLM,
        {
            "kind": "parsed",
            "parts": [
                {**_KENYA_FERTILITY, "sources": [{"text": _SHARED_TABLES}]},
                _KENYA_FERTILITY,
            ],
        },
        "source_ambiguous",
    ),
}


def _first_answer(case: str) -> tuple[TestClient, _Closable, list[dict]]:
    """The client of `case`, its model, and the parts its first answer states, each with
    the options its kind offers."""
    make_client, make_llm, request, reason = _CHOICE_CASES[case]
    llm = _Closable(make_llm())
    client = make_client(llm)
    response = client.post("/api/search/resolve", json={"input": request})
    assert response.status_code == 200, response.text
    parts = response.json()["parts"]
    assert parts[0]["no_data"]["reason"] == reason
    assert parts[0]["no_data"]["options"]
    return client, llm, parts


def _rebuilt_as(part: dict, reason: str) -> dict:
    """`part` as a rebuild states it: its timing aside, and for a choice kind rebuilt from
    its facts, its entity refs aside."""
    stated_afresh = {"timing_ms", *(("entity_refs",) if reason in _CHOICE_KINDS else ())}
    return {key: value for key, value in part.items() if key not in stated_afresh}


_CHOICE_KINDS = frozenset({"unit_not_resolved", "role_not_resolved"})


# A raw-text case answers one part, and the role sibling names no source, so only these
# cases have a sibling listing a source request.
_SOURCE_LISTING_CASES = ("entity-parsed", "currency-parsed", "source-parsed")


@pytest.mark.parametrize(
    ("case", "sibling_posts"),
    [
        *((case, "entry") for case in _CHOICE_CASES),
        *((case, "source") for case in _SOURCE_LISTING_CASES),
    ],
)
def test_a_choice_part_s_entry_rebuilds_it_beside_a_sibling_with_no_model_call(case, sibling_posts):
    """Every option kind's entry, posted verbatim beside its sibling's entry or in one of
    its sibling's source requests, rebuilds the part exactly, entry, restatement and
    options included, with no model call; the sibling keeps its spec_id."""
    with _shared_tables_catalogue() if case.startswith("source") else _no_catalogue():
        client, llm, parts = _first_answer(case)
        choosing, *siblings = parts
        if sibling_posts == "entry":
            request = {"kind": "dataset_resubmit", "entries": [p["entry"] for p in parts]}
        else:
            requests = [
                row["request"]
                for p in siblings
                for row in p.get("sources") or ()
                if "request" in row
            ]
            assert requests, f"{case}: no sibling lists a source request"
            request = requests[0]
        assert request["entries"][0] == choosing["entry"]
        assert choosing["entry"]["entry_kind"] == "placeholder"
        assert "form" in choosing["entry"]

        llm.closed = True
        rebuilt, *kept = _resubmitted(client, request)

        assert llm.calls == 0
        reason = choosing["no_data"]["reason"]
        assert _rebuilt_as(rebuilt, reason) == _rebuilt_as(choosing, reason)
        if reason in _CHOICE_KINDS:
            assert rebuilt["entity_refs"] == []
        if sibling_posts == "entry":
            for sibling, again in zip(siblings, kept, strict=True):
                assert (again.get("spec") or {}).get("spec_id") == (sibling.get("spec") or {}).get(
                    "spec_id"
                )


def test_a_choice_part_posted_as_a_parsed_entry_calls_the_model():
    """The control: a currency choice posted as a parsed entry of its restatement binds
    again, so the closed model refuses it, which the rows above would catch."""
    client, llm, parts = _first_answer("currency-parsed")
    choosing = parts[0]
    llm.closed = True
    entries = [{"entry_kind": "parsed", "part": choosing["restatement"]}, parts[1]["entry"]]
    _resubmitted(client, {"kind": "dataset_resubmit", "entries": entries})
    assert llm.calls > 0


def test_a_replay_that_fails_restates_the_part_as_its_stub(monkeypatch: pytest.MonkeyPatch):
    """A resolver read that fails while a sibling's click replays a part's form restates
    that part as the stub of its reason, and the click answers."""
    client, llm, parts = _first_answer("entity-parsed")

    async def failed(*args, **kwargs):
        raise TimeoutError("the resolver read ran out of time")

    monkeypatch.setattr(placeholder_replay, "resolve_parsed_entries", failed)
    llm.closed = True
    rebuilt, kept = _resubmitted(
        client, {"kind": "dataset_resubmit", "entries": [p["entry"] for p in parts]}
    )
    assert llm.calls == 0
    assert rebuilt["no_data"]["reason"] == "entity_ambiguous"
    assert not rebuilt["no_data"].get("options")
    assert rebuilt["entity_refs"] == []
    assert rebuilt["restatement"] == parts[0]["restatement"]
    assert kept["spec"]["spec_id"] == parts[1]["spec"]["spec_id"]


def _stubbed(part: dict, reason: str) -> None:
    """Assert `part` is the bare stub of `reason`: no options and no entity refs."""
    assert part["no_data"]["reason"] == reason
    assert not part["no_data"].get("options")
    assert part["entity_refs"] == []


def _with_form(entry: dict, form: dict) -> dict:
    return {**entry, "form": form}


def test_a_form_whose_replay_reaches_the_model_restates_the_stub():
    """A placeholder whose form now resolves through a bind, as when data moved under the
    session, comes back as the stub of its posted reason; the sibling keeps its answer."""
    client, llm, (choosing, sibling) = _first_answer("entity-parsed")
    llm.closed = True
    entries = [_with_form(choosing["entry"], _KENYA_FERTILITY), sibling["entry"]]
    rebuilt, kept = _resubmitted(client, {"kind": "dataset_resubmit", "entries": entries})
    assert llm.calls == 0
    _stubbed(rebuilt, "entity_ambiguous")
    assert kept["spec"]["spec_id"] == sibling["spec"]["spec_id"]


def test_a_form_that_refuses_for_another_reason_restates_the_stub():
    """A form whose replay refuses for a reason other than its entry's, with no model call
    and no degraded read, comes back as the stub of the posted reason."""
    client, llm, (choosing, sibling) = _first_answer("entity-parsed")
    llm.closed = True
    form = {"variable_text": FERTILITY, "entities": [{"text": "Atlantis"}]}
    entries = [_with_form(choosing["entry"], form), sibling["entry"]]
    rebuilt, _kept = _resubmitted(client, {"kind": "dataset_resubmit", "entries": entries})
    assert llm.calls == 0
    _stubbed(rebuilt, "entity_ambiguous")


def test_one_failed_replay_leaves_the_other_replays_rebuilt():
    """Each form replays apart: one that reaches the model and one whose pin the graph
    does not hold each restate their stub, and the third rebuilds exactly."""
    client, llm, (choosing, sibling) = _first_answer("entity-parsed")
    llm.closed = True
    unheld = {"variable_text": FERTILITY, "entities": [{"text": "Congo", "dcid": "country/NOPE"}]}
    entries = [
        choosing["entry"],
        _with_form(choosing["entry"], _KENYA_FERTILITY),
        _with_form(choosing["entry"], unheld),
        sibling["entry"],
    ]
    rebuilt, reached, failed, kept = _resubmitted(
        client, {"kind": "dataset_resubmit", "entries": entries}
    )
    assert llm.calls == 0
    assert _rebuilt_as(rebuilt, "entity_ambiguous") == _rebuilt_as(choosing, "entity_ambiguous")
    _stubbed(reached, "entity_ambiguous")
    _stubbed(failed, "entity_ambiguous")
    assert kept["spec"]["spec_id"] == sibling["spec"]["spec_id"]


def test_forms_past_the_replay_budget_restate_their_stub():
    """Forms replay up to the parsed door's part cap (`caps.max_parts`), in entry order;
    one past it comes back as its stub, and the click answers."""
    client, llm, (choosing, sibling) = _first_answer("entity-parsed")
    llm.closed = True
    entries = [choosing["entry"]] * (SEARCH_MAX_PARTS + 1) + [sibling["entry"]]
    *rebuilt, past, kept = _resubmitted(client, {"kind": "dataset_resubmit", "entries": entries})
    assert llm.calls == 0
    assert len(rebuilt) == SEARCH_MAX_PARTS
    assert all(part["no_data"]["options"] == choosing["no_data"]["options"] for part in rebuilt)
    _stubbed(past, "entity_ambiguous")
    assert kept["spec"]["spec_id"] == sibling["spec"]["spec_id"]


@pytest.mark.parametrize(
    ("case", "edit"),
    [
        (
            "currency-parsed",
            lambda entry: {**entry, "form": {**entry["form"], "unit_text": "US dollars"}},
        ),
        (
            "role-parsed",
            lambda entry: {**entry, "direction_readings": [{"Norway": "origin"}]},
        ),
    ],
    ids=["unit-text-resolves", "reading-misses-a-place"],
)
def test_choice_facts_the_form_no_longer_bears_out_restate_the_stub(case, edit):
    """A unit text that no longer refuses, or a reading that does not direct every untold
    place, restates the part as its stub, and the click answers."""
    client, llm, parts = _first_answer(case)
    choosing = parts[0]
    llm.closed = True
    entries = [edit(choosing["entry"]), *(part["entry"] for part in parts[1:])]
    rebuilt, *_ = _resubmitted(client, {"kind": "dataset_resubmit", "entries": entries})
    assert llm.calls == 0
    _stubbed(rebuilt, choosing["no_data"]["reason"])


def _replay_region(reason: str, *, degraded: bool) -> RegionResult:
    return RegionResult(
        variable_text=FERTILITY,
        status="no_data",
        specs=(),
        no_data_reason=reason,
        warnings=(),
        timing_by_step={},
        degraded=degraded,
    )


@pytest.mark.parametrize(
    ("reach", "degraded"), [(True, False), (False, True)], ids=["reached", "degraded"]
)
def test_a_replay_that_called_the_model_or_read_degraded_restates_the_stub(
    reach, degraded, monkeypatch: pytest.MonkeyPatch
):
    """Each guard alone stubs a replay: one whose leg called the model, though the leg
    then refused for the entry's own reason, and one whose read degraded."""
    entry = ResubmitPlaceholderEntry(
        variable_text=FERTILITY,
        status="no_data",
        reason="entity_ambiguous",
        form=ParsedPart.model_validate(
            {"variable_text": FERTILITY, "entities": [{"text": "Congo"}]}
        ),
    )

    async def resolved(entries, *, binder, **_kwargs):
        if reach:
            with contextlib.suppress(Exception):
                await binder.bind(None, llm=None)
        ((index, _),) = entries
        return {index: _replay_region("entity_ambiguous", degraded=degraded)}

    monkeypatch.setattr(placeholder_replay, "resolve_parsed_entries", resolved)
    clients = dict.fromkeys(
        (
            "graph",
            "resolver",
            "admission",
            "sdmx",
            "materialise_graph",
            "materialise_sdmx",
            "rate_cache",
            "population_memo",
            "place_options_pool",
            "coverage",
        )
    )
    rebuilt = asyncio.run(
        placeholder_replay.replayed_regions([(0, entry)], pac=False, deadline=0.0, **clients)
    )
    assert rebuilt.regions == {}
    # A stub that stands on a degraded read is lost; one whose leg reached the model is not.
    assert rebuilt.lost == (frozenset({0}) if degraded else frozenset())


def _done_after_replay(outcome, monkeypatch: pytest.MonkeyPatch) -> DoneEvent:
    """The `DoneEvent` of a click posting one entity_ambiguous placeholder whose form's
    replay gives `outcome`: an exception it raises, or the region it returns."""

    async def replayed(entries, **_kwargs):
        if isinstance(outcome, BaseException):
            raise outcome
        ((index, _),) = entries
        return {index: outcome}

    monkeypatch.setattr(placeholder_replay, "resolve_parsed_entries", replayed)
    entry = ResubmitPlaceholderEntry(
        variable_text=FERTILITY,
        status="no_data",
        reason="entity_ambiguous",
        form=ParsedPart.model_validate(
            {"variable_text": FERTILITY, "entities": [{"text": "Congo"}]}
        ),
    )
    graph = FakeGraph()
    params = EntryParams(
        deadline=time.monotonic() + 30,
        max_candidates=5,
        pac=False,
        stream_option_coverage=False,
        include_option_coverage=False,
        stream_observations=False,
        include_observations=False,
        include_skills=False,
        skills_index=None,
        coverage=empty_coverage_snapshot(),
        binder=GeminiBinder(),
    )

    async def drain() -> list[DoneEvent]:
        async with scoped_concurrency():
            events = dataset_resubmit.handle(
                DatasetResubmitInput(entries=[entry]),
                graph=graph,
                resolver=make_resolver(graph),
                admission=Admission(graph=graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                materialise_graph=None,
                materialise_sdmx=None,
                start_ms=0,
                params=params,
            )
            return [event async for event in events if isinstance(event, DoneEvent)]

    (done,) = asyncio.run(drain())
    return done


@pytest.mark.parametrize(
    ("outcome", "degraded"),
    [
        (TimeoutError("the replay ran past the deadline"), True),
        (_replay_region("entity_not_resolved", degraded=False), False),
    ],
    ids=["timed-out", "reason-mismatch"],
)
def test_a_stub_standing_on_a_failed_replay_marks_the_leg_degraded(
    outcome, degraded, monkeypatch: pytest.MonkeyPatch
):
    """A replay that ran out of time leaves a stub a later read may not repeat, so the
    click reports a degraded leg and no cache stores it; a replay that refused for another
    reason is deterministic, and its stub stays cacheable."""
    assert _done_after_replay(outcome, monkeypatch).degraded_leg is degraded


def test_the_replay_budget_ends_at_the_first_form_past_it(monkeypatch: pytest.MonkeyPatch):
    """The budget keeps forms in entry order up to the first that would pass it: a smaller
    form after that one is not replayed either."""
    monkeypatch.setattr(placeholder_replay.settings(), "max_entities", 2)

    def placeholder(*names: str) -> ResubmitPlaceholderEntry:
        return ResubmitPlaceholderEntry(
            variable_text=FERTILITY,
            status="no_data",
            reason="entity_ambiguous",
            form=ParsedPart.model_validate(
                {"variable_text": FERTILITY, "entities": [{"text": name} for name in names]}
            ),
        )

    entries = [
        (0, placeholder("Congo")),
        (1, placeholder("Kenya", "Norway")),
        (2, placeholder("Congo")),
    ]
    assert [index for index, _ in placeholder_replay.within_budget(entries)] == [0]
