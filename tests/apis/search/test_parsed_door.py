"""Tests the parsed door's HTTP schema, refusals, status parity, and SSE events."""

from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import dfo_apis.search.models.doors.schema as schema_module
import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service_module
from dfo_apis.search.models.doors.request import ParsedEntity, ParsedPart
from dfo_apis.search.reading.matches.entity_checks import check_entity_count
from dfo_apis.search.retrieval.units.base_year import TABLE_PROVENANCES
from dfo_apis.search.runtime.config import (
    SEARCH_MAX_CODE_PARTS,
    SEARCH_MAX_PART_ENTITIES,
    SEARCH_MAX_PARTS,
    settings,
)
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_data_tools.indexes.code_index.model.declarations import DATASETS
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import DatasetDeclaration
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import NotFound
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import ProvenanceRow, SourceRef
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from dfo_data_tools.materialise.rates.rate_tables import RateTableInvalidError
from dfo_data_tools.materialise.vocabulary.errors import UpstreamVersionChangedError
from search.engine.entry import parsed as parsed_entry
from search.engine.entry.interpreted import InterpretedRequest
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import PINNED_DATE, materialise_double_from_obs
from tests.apis.search.support._refusal_detail import assert_names_plainly
from tests.apis.search.support._search_app import search_app
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    fake_catalogue_service,
    restrictive_catalogue,
)
from tests.fixtures import FakeGraph, FakeLLM, _load_json, make_resolver

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_FERTILITY_SV = "FertilityRate_Person_Female"
_FERTILITY_KEN_KEY = f"{_FERTILITY_SV}|country/KEN"


def _fertility_kenya_graph(
    *, currency_units: dict | None = None, extra_nodes: dict | None = None
) -> FakeGraph:
    """Builds two provenance facets. `currency_units` can override the default roster, and
    `extra_nodes` adds graph nodes."""
    nodes = _load_json("graph_nodes.json")
    obs = _load_json("graph_obs.json")
    currency_kwargs = {} if currency_units is None else {"currency_units": currency_units}
    return FakeGraph(
        nodes={
            **nodes,
            "dc/base/FertilitySourceOne": {"label": "Fertility Source One"},
            "dc/base/FertilitySourceTwo": {"label": "Fertility Source Two"},
            **(extra_nodes or {}),
        },
        **currency_kwargs,
        obs={
            **obs,
            _FERTILITY_KEN_KEY: [
                {
                    "earliestDate": "2020",
                    "latestDate": "2020",
                    "obsCount": 1,
                    "dates": ["2020"],
                    "values": [4.5],
                    "provenanceId": "dc/base/FertilitySourceOne",
                    "importName": "FertilitySourceOne",
                },
                {
                    "earliestDate": "2019",
                    "latestDate": "2019",
                    "obsCount": 1,
                    "dates": ["2019"],
                    "values": [4.6],
                    "provenanceId": "dc/base/FertilitySourceTwo",
                    "importName": "FertilitySourceTwo",
                },
            ],
        },
    )


def make_client() -> TestClient:
    graph = _fertility_kenya_graph()
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
    )
    return TestClient(app, raise_server_exceptions=False)


def _fertility_kenya_payload(**overrides) -> dict:
    payload = {
        "input": {
            "kind": "parsed",
            "parts": [
                {
                    "variable_text": "fertility rate",
                    "entities": [{"text": "Kenya"}],
                }
            ],
        }
    }
    payload["input"].update(overrides)
    return payload


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    """Parse an SSE body into [(event_type, data_dict), ...], skipping `: ping` comments."""
    frames: list[tuple[str, dict]] = []
    event_type: str | None = None
    for line in body.splitlines():
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_type = line[len("event:") :].strip()
        elif line.startswith("data:") and event_type is not None:
            frames.append((event_type, json.loads(line[len("data:") :].strip())))
            event_type = None
    return frames


class TestBufferedAndSSETransports:
    def test_buffered_json_resolves(self):
        client = make_client()
        resp = client.post("/api/search/resolve", json=_fertility_kenya_payload())
        assert resp.status_code == 200
        assert resp.json()["status"] in ("definite", "candidates", "no_data")

    def test_sse_resolves(self):
        client = make_client()
        resp = client.post(
            "/api/search/resolve",
            json=_fertility_kenya_payload(),
            headers={"Accept": "text/event-stream"},
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        frames = _parse_sse(resp.text)
        response_frames = [data for ev, data in frames if ev == "response"]
        assert len(response_frames) == 1
        assert response_frames[0]["response"]["status"] in ("definite", "candidates", "no_data")

    def test_sse_event_vocabulary_matches_raw_text(self):
        # Parsed and raw-text requests share the default SSE events.
        # Coverage events require opt-in.
        client = make_client()
        resp = client.post(
            "/api/search/resolve",
            json=_fertility_kenya_payload(),
            headers={"Accept": "text/event-stream"},
        )
        frames = _parse_sse(resp.text)
        event_types = [ev for ev, _ in frames]
        for required in ("interpretation", "shape", "sentence", "response", "done"):
            assert required in event_types, event_types
        assert event_types.index("interpretation") < event_types.index("response")
        assert "facet_options" not in event_types
        terminals = [ev for ev in event_types if ev in ("done", "error")]
        assert terminals == ["done"]

    def test_sse_trailing_coverage_events_fire_under_include_option_coverage(self):
        # Coverage events trail the response. This standard family has no entity options.
        client = make_client()
        resp = client.post(
            "/api/search/resolve",
            json={
                **_fertility_kenya_payload(),
                "response_options": {"include_option_coverage": True},
            },
            headers={"Accept": "text/event-stream"},
        )
        frames = _parse_sse(resp.text)
        event_types = [ev for ev, _ in frames]
        assert "slot_options" in event_types
        assert "entity_options" not in event_types
        assert "facet_options" in event_types
        facet_events = [data for ev, data in frames if ev == "facet_options"]
        assert any(fe["axis"] == "provenance" for fe in facet_events)
        for fe in facet_events:
            assert fe["options"], fe
            # Facet options have no confirmation step, so SSE coverage remains null.
            assert all(opt["coverage"] is None for opt in fe["options"])

    def test_facet_options_buffered_and_sse_carry_the_same_content(self):
        # Transport split must match slot_options exactly: same content,
        # inline on the buffered path, trailing on SSE.
        client = make_client()
        payload = {
            **_fertility_kenya_payload(),
            "response_options": {"include_option_coverage": True},
        }

        buffered = client.post("/api/search/resolve", json=payload)
        assert buffered.status_code == 200
        buffered_facet_options = buffered.json()["parts"][0]["spec"]["resolved"]["facet_options"]
        assert buffered_facet_options

        sse = client.post(
            "/api/search/resolve", json=payload, headers={"Accept": "text/event-stream"}
        )
        sse_facet_events = [data for ev, data in _parse_sse(sse.text) if ev == "facet_options"]
        assert sse_facet_events

        # Ignore transport-only fields: SSE `spec_id` and omitted-versus-null coverage.
        def _shape(axis: str, options: list[dict], truncated: bool) -> dict:
            return {
                "axis": axis,
                "values": [opt["value"] for opt in options],
                "truncated": truncated,
            }

        buffered_shapes = sorted(
            (_shape(fo["axis"], fo["options"], fo["truncated"]) for fo in buffered_facet_options),
            key=lambda d: d["axis"],
        )
        sse_shapes = sorted(
            (_shape(ev["axis"], ev["options"], ev["truncated"]) for ev in sse_facet_events),
            key=lambda d: d["axis"],
        )
        assert buffered_shapes == sse_shapes


def _code_parts(count: int) -> list[dict]:
    return [{"variable_text": "debt service", "source_code": f"DT.CODE.{i}"} for i in range(count)]


class TestCapRefusalsEndToEnd:
    @pytest.mark.parametrize(
        ("parts", "pointer"),
        [
            pytest.param(
                [{"variable_text": ""}],
                "/input/parts/0/variable_text",
                id="empty-variable-text",
            ),
            pytest.param(
                [{"variable_text": "fertility rate"}] * (SEARCH_MAX_PARTS + 1),
                "/input/parts",
                id="oversized-parts",
            ),
            pytest.param(
                [*_code_parts(SEARCH_MAX_PARTS), {"variable_text": "fertility rate"}],
                "/input/parts",
                id="one-free-text-part-past-the-free-text-cap",
            ),
            pytest.param(
                _code_parts(SEARCH_MAX_CODE_PARTS + 1),
                "/input/parts",
                id="oversized-code-parts",
            ),
        ],
    )
    def test_invalid_parsed_request_refuses_request_invalid(
        self, parts: list[dict], pointer: str
    ) -> None:
        client = make_client()
        resp = client.post(
            "/api/search/resolve",
            json={"input": {"kind": "parsed", "parts": parts}},
        )
        assert resp.status_code == 400
        assert (resp.json()["code"], resp.json()["pointer"]) == ("request_invalid", pointer)

    @pytest.mark.parametrize(
        ("part", "pointer"),
        [
            pytest.param(
                {"variable_text": "debt service", "open_roles": ["sponsor"]},
                "/input/parts/0/open_roles/0",
                id="unrecognised-word",
            ),
            pytest.param(
                {
                    "variable_text": "debt service",
                    "entities": [{"text": "China", "role_text": "lender"}],
                    "open_roles": ["recipient", "creditor"],
                },
                "/input/parts/0/open_roles/1",
                id="role-an-entity-binds",
            ),
        ],
    )
    def test_an_open_role_the_part_cannot_leave_open_refuses_request_invalid(
        self, part: dict, pointer: str
    ) -> None:
        client = make_client()
        resp = client.post(
            "/api/search/resolve", json={"input": {"kind": "parsed", "parts": [part]}}
        )
        assert resp.status_code == 400
        assert (resp.json()["code"], resp.json()["pointer"]) == ("request_invalid", pointer)


class TestPartProvenance:
    def test_the_request_schema_lists_the_declared_datasets(self, monkeypatch):
        """Each declared dataset is one `const` value of `ParsedPart.provenance`, in rank
        order, carrying its label, description and opt-in flag from its declaration."""
        declared = [
            DatasetDeclaration(
                id=f"provenance/Table{rank}",
                label=f"Table {rank}",
                description=f"What table {rank} measures.",
                opt_in=rank == 1,
                absent_observation="zero",
                account="provider",
                rank=rank,
            )
            for rank in (1, 0)
        ]
        monkeypatch.setattr(schema_module, "DATASETS", tuple(declared))

        schema = schema_module.schema_payload()["request"]

        field = schema["$defs"]["ParsedPart"]["properties"]["provenance"]
        (named,) = [branch for branch in field["anyOf"] if branch.get("type") == "string"]
        assert named["oneOf"] == [
            {
                "const": "provenance/Table0",
                "title": "Table 0",
                "description": "What table 0 measures.",
                "x-opt-in": False,
            },
            {
                "const": "provenance/Table1",
                "title": "Table 1",
                "description": "What table 1 measures.",
                "x-opt-in": True,
            },
        ]

    def test_the_served_schema_lists_the_declared_datasets(self):
        client = make_client()
        body = client.get("/api/search/json-schema").json()
        field = body["request"]["$defs"]["ParsedPart"]["properties"]["provenance"]
        (named,) = [branch for branch in field["anyOf"] if branch.get("type") == "string"]
        assert {(value["const"], value["x-opt-in"]) for value in named["oneOf"]} == {
            (dataset.id, dataset.opt_in) for dataset in DATASETS
        }

    @pytest.mark.parametrize("provenance", [None, "declared"], ids=["absent", "declared"])
    def test_an_absent_or_declared_provenance_is_accepted(self, provenance: str | None):
        """A declared dataset the catalogue admits is accepted as a pin, as is no pin."""
        if provenance == "declared":
            provenance = next(iter(get_index().datasets))
        row = ProvenanceRow(
            id=next(iter(get_index().datasets)),
            data_commons=DFO,
            source=SourceRef(ref="dc/s/Declared", label="Declared"),
            name="Declared",
            url="https://example.org",
        )
        service = fake_catalogue_service(FakeCatalogue(provenances={row.id: row}))
        with catalogue_service_module.singleton.poisoned_for_test(service):
            client = make_client()
            resp = client.post(
                "/api/search/resolve",
                json={
                    "input": {
                        "kind": "parsed",
                        "parts": [{"variable_text": "fertility rate", "provenance": provenance}],
                    }
                },
            )
        assert resp.status_code == 200

    @pytest.mark.parametrize(
        ("request_input", "pointer"),
        [
            (
                {
                    "kind": "parsed",
                    "parts": [
                        {"variable_text": "fertility rate"},
                        {"variable_text": "fertility rate", "provenance": "provenance/Unknown"},
                    ],
                },
                "/input/parts/1/provenance",
            ),
            (
                {
                    "kind": "dataset_resubmit",
                    "entries": [
                        {
                            "entry_kind": "parsed",
                            "part": {
                                "variable_text": "fertility rate",
                                "provenance": "provenance/Unknown",
                            },
                        }
                    ],
                },
                "/input/entries/0/part/provenance",
            ),
            (
                {
                    "kind": "parsed",
                    "parts": [
                        {
                            "variable_text": "fertility rate",
                            "sources": [{"text": "IDS"}, {"ref": "provenance/Unknown"}],
                        }
                    ],
                },
                "/input/parts/0/sources/1",
            ),
        ],
        ids=["parsed", "dataset-resubmit", "source-mention"],
    )
    def test_an_unadmitted_provenance_refuses_request_invalid_pointing_at_the_field(
        self, request_input: dict, pointer: str
    ):
        """The catalogue admits no provenance, so the posted one names no admitted source."""
        service = fake_catalogue_service(restrictive_catalogue())
        with catalogue_service_module.singleton.poisoned_for_test(service):
            client = make_client()
            resp = client.post("/api/search/resolve", json={"input": request_input})
        assert resp.status_code == 400
        body = resp.json()
        assert (body["code"], body["pointer"]) == ("request_invalid", pointer)


class TestQueryEchoShape:
    def test_echo_reflects_parsed_entry_path(self):
        client = make_client()
        resp = client.post(
            "/api/search/resolve",
            json=_fertility_kenya_payload(raw_query="fertility rate in Kenya"),
        )
        assert resp.status_code == 200
        body = resp.json()
        echo = body["query_echo"]
        assert echo["entry_path"] == "parsed"
        assert echo["extract_skipped"] is True
        assert [p["variable_text"] for p in body["parts"]] == ["fertility rate"]
        assert echo["raw_query"] == "fertility rate in Kenya"

    def test_a_posted_request_reaches_the_fan_out_as_the_parsed_door(self, monkeypatch):
        """A client's post keeps door "parsed" and no query, whatever its `raw_query`."""
        seen: list[InterpretedRequest] = []
        original = parsed_entry.run_parts

        def spy(request, **kwargs):
            seen.append(request)
            return original(request, **kwargs)

        monkeypatch.setattr(parsed_entry, "run_parts", spy)
        resp = make_client().post(
            "/api/search/resolve",
            json=_fertility_kenya_payload(raw_query="fertility rate in Kenya"),
        )
        assert resp.status_code == 200
        assert [(r.door, r.query_text) for r in seen] == [("parsed", None)]


class TestRefusalStatusParityWithRawText:
    def test_same_utterance_resolves_the_same_status(self):
        client = make_client()
        with patch("dfo_apis.search.retrieval.plans.read_plan.date") as mock_date:
            mock_date.today.return_value = PINNED_DATE
            mock_date.side_effect = None
            raw_resp = client.post(
                "/api/search/resolve",
                json={
                    "input": {
                        "kind": "raw_text",
                        "query": "fertility rate in Kenya",
                    }
                },
            )
        parsed_resp = client.post("/api/search/resolve", json=_fertility_kenya_payload())
        assert raw_resp.status_code == parsed_resp.status_code == 200
        assert raw_resp.json()["status"] == parsed_resp.json()["status"]


def _post_unit_text(graph: FakeGraph, unit_text: str):
    client = TestClient(
        search_app(
            graph=graph, resolver=make_resolver(graph), llm=FakeLLM(), sdmx=FakeSdmxClient()
        ),
        raise_server_exceptions=False,
    )
    return client.post(
        "/api/search/resolve",
        json=_fertility_kenya_payload(
            parts=[
                {
                    "variable_text": "fertility rate",
                    "entities": [{"text": "Kenya"}],
                    "unit_text": unit_text,
                }
            ]
        ),
    )


def _table_provenance(base_years: list[str]) -> dict:
    return {
        "label": "Conversion tables",
        "arcs": {
            "lastDataRefreshDate": {"nodes": [{"value": "2026-10-01"}]},
            "deflatorBaseYear": {"nodes": [{"value": year} for year in base_years]},
        },
    }


class TestUnitNotResolvedCarriesUnitAlternatives:
    def test_an_ambiguous_currency_name_offers_its_iso_codes_as_resubmittable_values(self):
        resp = _post_unit_text(_fertility_kenya_graph(), "kwachas")
        assert resp.status_code == 200
        no_data = resp.json()["parts"][0]["no_data"]
        assert no_data["reason"] == "unit_not_resolved"
        assert no_data["unit_alternatives"] == [
            {"currency": "MWK", "label": "Malawian kwacha"},
            {"currency": "ZMW", "label": "Zambian kwacha"},
        ]

    def test_an_unparseable_phrase_carries_no_unit_alternatives(self):
        resp = _post_unit_text(_fertility_kenya_graph(), "zorkmids")
        assert resp.status_code == 200
        no_data = resp.json()["parts"][0]["no_data"]
        assert no_data["reason"] == "unit_not_resolved"
        assert "unit_alternatives" not in no_data


class TestConstantPricesCompleteFromTheConversionTables:
    def test_disagreeing_table_base_years_refuse_capability_unavailable(self):
        dac, imf = TABLE_PROVENANCES
        graph = _fertility_kenya_graph(
            extra_nodes={dac: _table_provenance(["2024"]), imf: _table_provenance(["2023"])}
        )
        resp = _post_unit_text(graph, "constant prices")
        assert resp.status_code == 501
        body = resp.json()
        assert body["code"] == "capability_unavailable"
        assert "deflatorBaseYear" in body["detail"]

    def test_a_table_declaring_many_base_years_names_them_plainly(self):
        dac, imf = TABLE_PROVENANCES
        years = [str(year) for year in range(2018, 2025)]
        graph = _fertility_kenya_graph(
            extra_nodes={dac: _table_provenance(years), imf: _table_provenance(["2024"])}
        )
        resp = _post_unit_text(graph, "constant prices")
        assert resp.status_code == 501
        body = resp.json()
        assert body["code"] == "capability_unavailable"
        assert_names_plainly(body["detail"], years)

    def test_an_absent_table_provenance_refuses_capability_unavailable(self):
        resp = _post_unit_text(_fertility_kenya_graph(), "constant prices")
        assert resp.status_code == 501
        assert resp.json()["code"] == "capability_unavailable"


def _post_two_parts(graph: FakeGraph, unit_text: str):
    """Post two parsed parts, so the request runs the degrading multi-part fan-out."""
    part = {"variable_text": "fertility rate", "entities": [{"text": "Kenya"}]}
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {_FERTILITY_KEN_KEY: graph._obs[_FERTILITY_KEN_KEY]}
    )
    client = TestClient(
        search_app(
            graph=graph,
            resolver=make_resolver(graph),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
        ),
        raise_server_exceptions=False,
    )
    return client.post(
        "/api/search/resolve",
        json=_fertility_kenya_payload(parts=[part, {**part, "unit_text": unit_text}]),
    )


class TestMultiPartRateTableFailuresRefuseTheRequest:
    """A conversion-table failure in one leg refuses the request. No part degrades to a
    placeholder no_data."""

    def test_an_absent_table_provenance_refuses_capability_unavailable(self):
        resp = _post_two_parts(_fertility_kenya_graph(), "constant prices")
        assert resp.status_code == 501
        assert resp.json()["code"] == "capability_unavailable"

    @pytest.mark.parametrize(
        ("exc", "status", "code"),
        [
            pytest.param(
                RateTableInvalidError("table has no lastDataRefreshDate"),
                501,
                "capability_unavailable",
                id="capability_unavailable",
            ),
            pytest.param(
                UpstreamVersionChangedError("table moved during its load"),
                503,
                "upstream_version_changed",
                id="upstream_version_changed",
            ),
        ],
    )
    def test_a_conversion_decision_failure_serves_its_problem(self, exc, status, code):
        def _raise(*_args, **_kwargs):
            raise exc

        with patch("search.engine.region.phase_answer.decide_spec_unit", _raise):
            resp = _post_two_parts(_fertility_kenya_graph(), "US dollars")
        assert resp.status_code == status
        assert resp.json()["code"] == code


def _places(names: list[str], *, pinned: int = 0) -> list[dict]:
    """Entity rows for `names`, the first `pinned` of them posted with a dcid."""
    return [
        {"text": name, "dcid": f"country/{name}"} if i < pinned else {"text": name}
        for i, name in enumerate(names)
    ]


def _chunks(names: list[str], *, coded: bool) -> list[dict]:
    """Parts of at most `SEARCH_MAX_PART_ENTITIES` rows over `names`, each naming a code
    when `coded`."""
    return [
        {
            "variable_text": "debt service",
            "entities": [
                {"text": name} for name in names[start : start + SEARCH_MAX_PART_ENTITIES]
            ],
            **({"source_code": f"DT.CODE.{start}"} if coded else {}),
        }
        for start in range(0, len(names), SEARCH_MAX_PART_ENTITIES)
    ]


_COUNTRIES = [f"Country{i:02d}" for i in range(54)]


def _past_the_entity_cap() -> list[dict]:
    """Seven code parts, within the part cap, naming 98 distinct entities: 96 names to
    resolve and two pinned dcids to confirm."""
    return [
        *_chunks([f"Place{i}" for i in range(96)], coded=True),
        {
            "variable_text": "debt service",
            "source_code": "DT.CODE.PINNED",
            "entities": _places(["Pinned0", "Pinned1"], pinned=2),
        },
    ]


class TestEntityCap:
    """A request names at most `max_entities` distinct entities across its parts: the dcids
    `confirm_part_pins` reads and the names `per_part_pre_resolved` resolves."""

    @pytest.mark.parametrize(
        ("parts", "refused"),
        [
            pytest.param(
                _chunks(
                    [f"Place{i}" for i in range(SEARCH_MAX_PARTS * SEARCH_MAX_PART_ENTITIES)],
                    coded=False,
                ),
                False,
                id="six-free-text-parts-of-sixteen",
            ),
            pytest.param(
                [
                    {
                        "variable_text": "debt service",
                        "source_code": f"DT.CODE.{i}",
                        "entities": [
                            {"text": _COUNTRIES[(i * 7 + k) % len(_COUNTRIES)]}
                            for k in range(SEARCH_MAX_PART_ENTITIES)
                        ],
                    }
                    for i in range(SEARCH_MAX_CODE_PARTS)
                ],
                False,
                id="code-parts-over-the-same-54-countries",
            ),
            pytest.param(
                [
                    *_chunks([f"Place{i}" for i in range(95)], coded=True),
                    *[
                        {
                            "variable_text": "debt",
                            "source_code": f"DT.X.{i}",
                            "entities": _places(["Pinned"], pinned=1),
                        }
                        for i in range(3)
                    ],
                ],
                False,
                id="one-dcid-pinned-in-three-parts-counts-once",
            ),
            pytest.param(
                [
                    *_chunks([f"Place{i}" for i in range(96)], coded=True),
                    {
                        "variable_text": "debt",
                        "source_code": "DT.X",
                        "entities": _places(["Pinned"], pinned=1),
                    },
                ],
                True,
                id="a-pinned-dcid-counts-beside-the-names",
            ),
            pytest.param(
                _chunks([f"Place{i}" for i in range(97)], coded=True), True, id="ninety-seven"
            ),
        ],
    )
    def test_the_cap_counts_pinned_dcids_and_names(self, parts, refused):
        parsed = [ParsedPart.model_validate(part) for part in parts]
        if not refused:
            check_entity_count(parsed, pointer="/input/parts")
            return
        with pytest.raises(EngineInputError) as excinfo:
            check_entity_count(parsed, pointer="/input/parts")
        assert (excinfo.value.code, excinfo.value.pointer) == ("request_invalid", "/input/parts")

    @pytest.mark.parametrize(
        ("body", "pointer"),
        [
            pytest.param(
                {"kind": "parsed", "parts": _past_the_entity_cap()},
                "/input/parts",
                id="parsed",
            ),
            pytest.param(
                {
                    "kind": "dataset_resubmit",
                    "entries": [
                        {"entry_kind": "parsed", "part": part} for part in _past_the_entity_cap()
                    ],
                },
                "/input/entries",
                id="dataset-resubmit",
            ),
        ],
    )
    def test_a_request_past_the_cap_refuses_before_any_read(self, body, pointer, monkeypatch):
        reads: list[str] = []

        async def confirm(parts, **_):
            reads.append("confirm_part_pins")
            return [{} for _ in parts]

        async def resolve(self, names, *args, **kwargs):
            reads.append("resolve")
            return [NotFound() for _ in names]

        monkeypatch.setattr(parsed_entry, "confirm_part_pins", confirm)
        monkeypatch.setattr(EntityResolver, "resolve", resolve)

        resp = make_client().post("/api/search/resolve", json={"input": body})

        assert resp.status_code == 400
        assert (resp.json()["code"], resp.json()["pointer"]) == ("request_invalid", pointer)
        assert reads == []

    def test_per_part_pre_resolved_runs_at_most_the_leg_limit_of_batches_at_once(self):
        """Each surface an identity is posted under is its own resolver batch, and no more
        than `max_variable_concurrency` of them run at once."""
        parts = [
            ParsedPart(
                variable_text="debt service",
                source_code=f"DT.CODE.{i}",
                entities=[ParsedEntity(text=f"Kenya {i}", name="Kenya")],
            )
            for i in range(SEARCH_MAX_CODE_PARTS)
        ]
        running = peak = calls = 0

        class _Resolver:
            async def resolve(self, names):
                nonlocal running, peak, calls
                running += 1
                calls += 1
                peak = max(peak, running)
                await asyncio.sleep(0)
                running -= 1
                return [NotFound() for _ in names]

        asyncio.run(
            parsed_entry.per_part_pre_resolved(
                parts,
                [{} for _ in parts],
                surfaces=[{"Kenya": f"Kenya {i}"} for i in range(len(parts))],
                resolver=_Resolver(),
                deadline=time.monotonic() + 30,
            )
        )

        assert calls == len(parts)
        assert peak == settings().max_variable_concurrency

    def test_per_part_pre_resolved_stops_every_batch_once_one_fails(self):
        """A failing resolver batch cancels the batches in flight, and no queued batch
        starts after the failure reaches the caller."""
        parts = [
            ParsedPart(
                variable_text="debt service",
                source_code=f"DT.CODE.{i}",
                entities=[ParsedEntity(text=f"Kenya {i}", name="Kenya")],
            )
            for i in range(SEARCH_MAX_CODE_PARTS)
        ]
        starts = cancelled = 0

        class _Resolver:
            async def resolve(self, names):
                nonlocal starts, cancelled
                starts += 1
                if starts == 1:
                    await asyncio.sleep(0)
                    raise RuntimeError("resolver down")
                try:
                    for _ in range(5):
                        await asyncio.sleep(0)
                except asyncio.CancelledError:
                    cancelled += 1
                    raise
                return [NotFound() for _ in names]

        async def run() -> tuple[int, int]:
            with pytest.raises(RuntimeError, match="resolver down"):
                await parsed_entry.per_part_pre_resolved(
                    parts,
                    [{} for _ in parts],
                    surfaces=[{"Kenya": f"Kenya {i}"} for i in range(len(parts))],
                    resolver=_Resolver(),
                    deadline=time.monotonic() + 30,
                )
            starts_at_failure = starts
            for _ in range(20):
                await asyncio.sleep(0)
            return starts_at_failure, starts

        starts_at_failure, starts_after = asyncio.run(run())

        assert starts_at_failure < len(parts)
        assert starts_after == starts_at_failure
        assert cancelled == starts_at_failure - 1


class TestCapabilitiesPublishLiveDoorAndCaps:
    def test_capabilities_publish_parsed_live_and_the_new_caps(self):
        client = make_client()
        body = client.get("/api/search/capabilities").json()
        doors = {d["name"]: d["live"] for d in body["doors"]}
        assert doors["parsed"] is True
        assert "max_parts" in body["caps"]
        assert "max_code_parts" in body["caps"]
        assert "max_variable_text_chars" in body["caps"]


class TestSchemaReflectsPartsShape:
    def test_schema_request_defines_parsed_input_with_parts(self):
        client = make_client()
        body = client.get("/api/search/json-schema").json()
        defs = body["request"]["$defs"]
        assert "ParsedInput" in defs
        parsed_input = defs["ParsedInput"]
        assert "parts" in parsed_input["properties"]
        part_ref_schema = defs["ParsedPart"]
        assert set(part_ref_schema["properties"]) == {
            "variable_text",
            "entities",
            "time_text",
            "unit_text",
            "sources",
            "source_text",
            "provenance",
            "source_code",
            "operations",
            "open_roles",
            "separate",
            "dates",
            "unit",
            "quantity",
            "qualifiers",
            "breakdowns",
            "purpose_codes",
        }
        assert defs["ParsedInput"]["additionalProperties"] is False
        assert defs["ParsedPart"]["additionalProperties"] is False
