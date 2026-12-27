"""Legacy HTTP assertions retained for rollback."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service_module
import tests.apis.search.test_parsed_door as shared
from dfo_apis.search.retrieval.units.base_year import TABLE_PROVENANCES
from dfo_apis.search.runtime.config import SEARCH_MAX_CODE_PARTS, SEARCH_MAX_PARTS
from dfo_data_tools.indexes.code_index.model.declarations import DATASETS
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import NotFound
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import ProvenanceRow, SourceRef
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from dfo_data_tools.materialise.rates.rate_tables import RateTableInvalidError
from dfo_data_tools.materialise.vocabulary.errors import UpstreamVersionChangedError
from search.engine.entry import parsed as parsed_entry
from search.engine.entry.interpreted import InterpretedRequest
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import materialise_double_from_obs
from tests.apis.search.support._refusal_detail import assert_names_plainly
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_parsed_door import (
    _FERTILITY_KEN_KEY,
    _code_parts,
    _fertility_kenya_graph,
    _fertility_kenya_payload,
    _parse_sse,
    _past_the_entity_cap,
    _table_provenance,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    fake_catalogue_service,
    restrictive_catalogue,
)
from tests.fixtures import FakeGraph, FakeLLM, PinnedDatetime, make_resolver

pytestmark = shared.pytestmark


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
        with patch("dfo_apis.search.runtime.durable_memo.datetime", PinnedDatetime):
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


class TestV1PartProvenance(shared.TestPartProvenance):
    test_the_request_schema_lists_the_declared_datasets = None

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


class TestV1EntityCap(shared.TestEntityCap):
    test_the_cap_counts_pinned_dcids_and_names = None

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

    test_pre_resolution_runs_at_most_the_leg_limit_of_batches_at_once = None
    test_pre_resolution_stops_every_batch_once_one_fails = None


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


def make_client() -> TestClient:
    graph = _fertility_kenya_graph()
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
    )
    return TestClient(app, raise_server_exceptions=False)
