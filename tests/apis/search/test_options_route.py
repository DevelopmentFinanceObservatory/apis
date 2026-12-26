"""Tests the mounted `/api/search/options` route, including responses, refusals, deadlines, and wire shape."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dfo_apis.search.models.options import OptionsFor, OptionsRequest
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from search.engine import role_options as options_module
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._held_loop import HeldLoop
from tests.apis.search.support._options_fixtures import (
    KENYA_DCID,
    options_client,
    options_request,
    pin_arm_options_request,
    place_graph,
)
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_options_population import (
    IDS_BY_CREDITOR,
    IDS_MEMBERS,
    ids_identity,
    ids_reader,
)
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_option_reads_finished_while_the_loop_was_held_are_kept(
    monkeypatch: pytest.MonkeyPatch, held_loop: HeldLoop
):
    """Other work holds the loop past the deadline's timer and each of the door's two reads
    finishes inside the hold, so the options are served instead of a timeout."""
    computed = object()
    monkeypatch.setattr(options_module, "resolve_options_target", lambda *_a, **_k: object())
    monkeypatch.setattr(options_module, "compute_options", lambda *_a, **_k: computed)
    monkeypatch.setattr(
        options_module, "get_coverage_service", lambda: SimpleNamespace(snapshot=lambda: None)
    )
    monkeypatch.setattr(options_module, "current_catalogue", lambda: None)
    deps = SimpleNamespace(
        graph=object(),
        materialise_graph=object(),
        materialise_sdmx=None,
        population_memo=None,
        options_response_cache=None,
    )
    body = options_request(entities={"observationAbout": [KENYA_DCID]})

    served = asyncio.run(options_module.role_options(body, deps))  # type: ignore[arg-type]

    assert served is computed
    assert len(held_loop.loops) == 2


# ---------------------------------------------------------------------------
# The mounted route: POST /api/search/options.
# ---------------------------------------------------------------------------


class TestOptionsRoute:
    def test_successful_round_trip(self):
        """A resolving identity returns the response envelope with Kenya's option."""
        body = options_request(entities={"observationAbout": [KENYA_DCID]}).model_dump(
            by_alias=True, mode="json"
        )
        resp = options_client().post("/api/search/options", json=body)
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["for"] == {"role": "observationAbout"}  # scope unset -> omitted, not null
        assert "diagnostics" in payload
        dcids = {i["value"]["ref"]["ref"] for i in payload["options"]["items"]}
        assert dcids == {KENYA_DCID}

    def test_refusal_surfaces_as_problem_body(self):
        """A pinned-ask refusal returns a shared RFC 9457 problem body."""
        body = pin_arm_options_request().model_dump(by_alias=True, mode="json")
        resp = options_client().post("/api/search/options", json=body)
        assert resp.status_code == 400
        assert resp.headers["content-type"].startswith("application/problem+json")
        assert resp.json()["code"] == "request_invalid"

    def test_a_posted_member_list_is_refused_at_its_pointer(self):
        """The identity alone decides the members, so a posted list is an unknown field,
        refused before any read."""
        body = options_request(entities={"observationAbout": [KENYA_DCID]}).model_dump(
            by_alias=True, mode="json"
        )
        body["resolved_stat_var_dcids"] = ["LifeExpectancy_Person"]
        resp = options_client().post("/api/search/options", json=body)
        assert resp.status_code == 400
        payload = resp.json()
        assert (payload["code"], payload["pointer"]) == (
            "request_invalid",
            "/resolved_stat_var_dcids",
        )

    def test_elapsed_request_deadline_refuses_504(self, search_settings):
        """Both off-loop route steps share one request deadline.

        The minimum positive timeout expires before either step, without a slow fixture."""
        search_settings(request_timeout_s=1e-12)
        body = options_request(entities={"observationAbout": [KENYA_DCID]}).model_dump(
            by_alias=True, mode="json"
        )
        resp = options_client().post("/api/search/options", json=body)
        assert resp.status_code == 504
        assert resp.headers["content-type"].startswith("application/problem+json")
        payload = resp.json()
        assert payload["code"] == "timeout"
        assert payload["retryable"] is True

    def test_option_target_invalid_reaches_the_wire_as_422(self):
        """A role the resolved population does not declare (see
        options.resolve's own option_target_invalid check) reaches the wire
        as the contract's own 422, not a generic 400."""
        body = options_request(
            entities={"observationAbout": [KENYA_DCID]}, role="destination"
        ).model_dump(by_alias=True, mode="json")
        resp = options_client().post("/api/search/options", json=body)
        assert resp.status_code == 422
        assert resp.json()["code"] == "option_target_invalid"

    @pytest.mark.usefixtures(
        "_held_families_read_off_the_loop",
        "_label_reads_inline",
        "_pin_extract_date",
        "_related_reads_inline",
        "_reset_trace_id",
        "unlisted_index",
    )
    def test_an_ids_total_asked_for_origin_offers_its_creditors(self, monkeypatch):
        """The posted total declares only the debtor; the door reads the by-creditor twin,
        whose coverage lists the creditors lending to the bound debtor."""
        patch_coverage(
            monkeypatch,
            [
                (IDS_BY_CREDITOR, "f1", "country/CHN", KENYA_DCID, [2020]),
                (IDS_BY_CREDITOR, "f1", "country/FRA", KENYA_DCID, [2020]),
            ],
            role_names={
                IDS_BY_CREDITOR: RoleNames(
                    donor="financingProvider", recipient="financingRecipient"
                )
            },
        )
        graph = FakeGraph(
            nodes={
                KENYA_DCID: {"label": "Kenya", "type": "Country"},
                "country/CHN": {"label": "China", "type": "Country"},
                "country/FRA": {"label": "France", "type": "Country"},
            }
        )
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
                materialise_graph=ids_reader(IDS_MEMBERS),
            ),
            raise_server_exceptions=False,
        )
        req = OptionsRequest(
            identity=ids_identity({"destination": [KENYA_DCID]}),
            **{"for": OptionsFor(role="origin")},
        )

        resp = client.post("/api/search/options", json=req.model_dump(by_alias=True, mode="json"))

        assert resp.status_code == 200, resp.text
        dcids = [i["value"]["ref"]["ref"] for i in resp.json()["options"]["items"]]
        assert dcids == ["country/CHN", "country/FRA"]

    @pytest.mark.usefixtures("unlisted_index")
    def test_a_flow_axis_ask_with_coverage_answers_as_the_base_release(self, monkeypatch):
        """With every switch off the version 1 door answers a flow-axis ask with coverage
        exactly as the base release did: the recorded `for` and `options`."""
        payload = _ids_origin_options(monkeypatch, include_coverage=True)

        recorded = json.loads(_V1_ORIGIN_WITH_COVERAGE.read_text())
        assert {"for": payload["for"], "options": payload["options"]} == recorded

    def test_materialise_graph_uninitialised_refuses_503(self):
        """Every options request needs a materialise_graph: population
        derivation is load-bearing, so app.py's own route-entry None guard
        refuses before resolve_options_target ever runs."""
        body = options_request(entities={"observationAbout": [KENYA_DCID]}).model_dump(
            by_alias=True, mode="json"
        )
        graph = place_graph()
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
            ),
            raise_server_exceptions=False,
        )
        resp = client.post("/api/search/options", json=body)
        assert resp.status_code == 503
        assert resp.json()["code"] == "service_unavailable"


_V1_ORIGIN_WITH_COVERAGE = (
    Path(__file__).parents[2] / "fixtures" / "options_v1" / "ids_origin_with_coverage.json"
)
"""The version 1 options door's `for` and `options` for `_ids_origin_options` with coverage,
recorded on the base release."""


def _ids_origin_options(monkeypatch: pytest.MonkeyPatch, *, include_coverage: bool) -> dict:
    """The options door's response to the origin ask of an IDS total bound to Kenya, whose
    by-creditor twin's coverage lists China and France."""
    patch_coverage(
        monkeypatch,
        [
            (IDS_BY_CREDITOR, "f1", "country/CHN", KENYA_DCID, [2018, 2020]),
            (IDS_BY_CREDITOR, "f1", "country/FRA", KENYA_DCID, [2020]),
        ],
        role_names={
            IDS_BY_CREDITOR: RoleNames(donor="financingProvider", recipient="financingRecipient")
        },
    )
    graph = FakeGraph(
        nodes={
            KENYA_DCID: {"label": "Kenya", "type": "Country"},
            "country/CHN": {"label": "China", "type": "Country"},
            "country/FRA": {"label": "France", "type": "Country"},
        }
    )
    client = TestClient(
        search_app(
            graph=graph,
            resolver=make_resolver(graph),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}),
            materialise_graph=ids_reader(IDS_MEMBERS),
        ),
        raise_server_exceptions=False,
    )
    req = OptionsRequest(
        identity=ids_identity({"destination": [KENYA_DCID]}),
        include_coverage=include_coverage,
        **{"for": OptionsFor(role="origin")},
    )
    resp = client.post("/api/search/options", json=req.model_dump(by_alias=True, mode="json"))
    assert resp.status_code == 200, resp.text
    return resp.json()


def _nulls(payload, path: str = "") -> list[str]:
    """Every JSON path in `payload` whose value is null."""
    if payload is None:
        return [path or "<root>"]
    if isinstance(payload, dict):
        return [p for k, v in payload.items() for p in _nulls(v, f"{path}/{k}")]
    if isinstance(payload, list):
        return [p for i, v in enumerate(payload) for p in _nulls(v, f"{path}/{i}")]
    return []


class TestOptionsRouteWireShape:
    """Checks JSON wire shape. Absent fields mean unrequested.
    SSE uses null for unconfirmed coverage."""

    def test_no_absent_member_is_emitted_as_null(self):
        """A blanket check rather than a per-field list, so a new optional
        member added to any model in this envelope is covered by default
        instead of needing its own case here."""
        body = options_request(entities={"observationAbout": [KENYA_DCID]}).model_dump(
            by_alias=True, mode="json"
        )
        resp = options_client().post("/api/search/options", json=body)
        assert resp.status_code == 200
        assert _nulls(resp.json()) == []

    def test_unprobed_coverage_is_omitted_not_null(self):
        """The default request never probes coverage (include_coverage
        defaults false), so emitting `coverage: null` per item would claim a
        probe that never ran."""
        body = options_request(entities={"observationAbout": [KENYA_DCID]}).model_dump(
            by_alias=True, mode="json"
        )
        resp = options_client().post("/api/search/options", json=body)
        items = resp.json()["options"]["items"]
        assert items, "fixture must return at least one item for this to assert anything"
        assert all("coverage" not in item for item in items)

    def test_requested_coverage_is_present_on_the_wire(self):
        """The other half of the contract: omission means "not requested", so
        asking for coverage must actually put it in the body -- otherwise the
        test above would pass on a response that dropped it wholesale."""
        body = options_request(
            entities={"observationAbout": [KENYA_DCID]}, include_coverage=True
        ).model_dump(by_alias=True, mode="json")
        resp = options_client().post("/api/search/options", json=body)
        assert resp.status_code == 200
        items = resp.json()["options"]["items"]
        assert items
        assert all("coverage" in item for item in items)
        assert _nulls(resp.json()) == []

    def test_for_is_serialised_under_its_alias(self):
        """`for_` is a reserved-word field name aliased to the contract's
        `for`; the field name must never reach the wire."""
        body = options_request(entities={"observationAbout": [KENYA_DCID]}).model_dump(
            by_alias=True, mode="json"
        )
        resp = options_client().post("/api/search/options", json=body)
        assert resp.status_code == 200
        payload = resp.json()
        assert "for" in payload
        assert "for_" not in payload

    def test_requested_scope_is_echoed_on_the_wire(self):
        """Omission must be the only reason a member is absent: an explicitly
        requested scope round-trips into the echoed `for`."""
        body = options_request(
            entities={"observationAbout": [KENYA_DCID]}, scope="peers"
        ).model_dump(by_alias=True, mode="json")
        resp = options_client().post("/api/search/options", json=body)
        assert resp.status_code == 200
        assert resp.json()["for"] == {"role": "observationAbout", "scope": "peers"}
