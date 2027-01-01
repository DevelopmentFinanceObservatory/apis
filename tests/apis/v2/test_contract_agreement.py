"""Answers the `/v2` document states that no other offline test reaches: route 6 reads no
credential, a whole create's answer always has `whole`, an option
states a coverage only with both its years, and an open window's end can be null."""

from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.identities.adapter import requested_window
from dfo_apis.datasets.serving.builds.facts import trace_facts
from dfo_apis.search.models.spec.options import SlotOption
from dfo_apis.search.models.terms.grammar import GraphRef, SlotValue, TimeWindow
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.plans.coverage import CoverageForm, answer_coverage
from dfo_apis.search.retrieval.plans.read_plan import confirming_years, plan_standard
from dfo_apis.stores.specs.registry import V2Stored
from dfo_apis.v2 import definitions, options
from dfo_apis.v2.limits import ledger
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from tests.apis.v2.support import contract, schema_errors

_DATASET = f"spec_{'0' * 32}"


def test_a_spent_allowance_is_named_as_the_published_limits_name_it() -> None:
    """The contract lists the classes with a daily limit, and every class the ledger counts by the
    day is one of them, so a client finds the limit it met. Model spend is listed beside them."""
    limits = [tier for tier in contract()["x-limits"].values() if isinstance(tier, dict)]
    daily = {name for tier in limits for name, limit in tier.items() if "day" in limit}
    allowances = contract()["components"]["schemas"]["ProblemParams"]["properties"]["allowance"]
    assert set(allowances["enum"]) == daily | {"model_spend"}

    window = ledger.Window(limit=1, used=1, reset_seconds=60)
    counted = {
        value
        for name, value in vars(ledger).items()
        if name.endswith("_CLASS") and isinstance(value, str) and name != "SPEND_CLASS"
    }
    named = {
        ledger.CountExhausted(metered_class=each, window=window).params["allowance"]
        for each in counted
    }
    assert named == daily
    refusals = [
        ledger.CallerSpendExhausted(
            share=ledger.Share.ANONYMOUS, reset_seconds=60, in_flight=in_flight
        )
        for in_flight in (False, True)
    ] + [
        ledger.SpendExhausted(
            share=ledger.Share.ANONYMOUS, hourly=True, window=window, in_flight=in_flight
        )
        for in_flight in (False, True)
    ]
    causes: dict[str, set[str]] = {}
    for refusal in refusals:
        causes.setdefault(refusal.code, set()).add(refusal.cause or "")
        if refusal.code == "allowance_exhausted":
            assert refusal.params == {"allowance": "model_spend"}
    registry = contract()["x-problem-registry"]
    for code, served in causes.items():
        assert served <= set(registry[code]["causes"])


@pytest.mark.parametrize(
    "headers",
    [
        [("Authorization", "Bearer not-a-token")],
        [("Authorization", "Bearer a"), ("Authorization", "Bearer b")],
        [("X-API-Key", "k")],
    ],
    ids=["bad-token", "repeated-authorization", "x-api-key"],
)
def test_route_6_reads_no_credential(headers) -> None:
    """Each request reaches the id check, which refuses the malformed id, so the document
    lists no 401 unauthenticated on the route."""
    app = build_v2_app([RouteGroup.DATASETS], datasets=SimpleNamespace())  # type: ignore[arg-type]
    response = TestClient(app).get("/v2/datasets/not-an-id", headers=headers)

    assert (response.status_code, response.json()["code"]) == (404, "not_found")
    operation = contract()["paths"]["/v2/datasets/{id}"]["get"]
    assert "Authorization" not in operation["x-reads-headers"]
    assert "unauthenticated" not in operation["x-problem-codes"]


def test_each_operation_declares_the_status_of_every_problem_code_it_lists() -> None:
    """An operation's `default` response admits any problem status, so a served answer alone
    never shows that a listed code's own status is undeclared."""
    document = contract()
    registry = document["x-problem-registry"]
    undeclared = [
        (operation["operationId"], code)
        for item in document["paths"].values()
        for operation in item.values()
        if isinstance(operation, dict) and "responses" in operation
        for code in operation.get("x-problem-codes", ())
        if str(registry[code]["status"]) not in operation["responses"]
    ]
    assert undeclared == []


def test_the_first_party_component_reads_list_the_codes_of_the_public_code_they_run() -> None:
    """The drawing is the public read behind a principal proof, and the legacy drawing passes
    the admission and the page seats every component read does, whose codes are the listing's."""
    codes = {
        operation["operationId"]: set(operation["x-problem-codes"])
        for item in contract()["paths"].values()
        for operation in item.values()
        if isinstance(operation, dict) and "x-problem-codes" in operation
    }
    assert codes["getComponent"] - codes["getComponentDrawing"] == set()
    assert codes["listComponents"] - codes["getLegacyCardDrawing"] == set()


@pytest.mark.parametrize(
    ("stored", "status"), [(V2Stored.NEW, 201), (V2Stored.EXISTING, 200)], ids=str
)
def test_a_whole_create_always_answers_with_the_whole(monkeypatch, stored, status) -> None:
    whole = {
        "axis": "recipient",
        "kind": "sum_of_members",
        "option": {"id": "sum_of_members", "label": "All recipients"},
    }
    body = {
        "id": _DATASET,
        "kind": "base",
        "latest_version": None,
        "links": {"versions": f"/v2/datasets/{_DATASET}/versions"},
    }
    monkeypatch.setattr(definitions, "_whole_edited", lambda *_: (_DATASET, b"{}", whole))
    monkeypatch.setattr(definitions, "store_definition", lambda *_, **__: stored)
    monkeypatch.setattr(definitions, "serving_release", lambda _: None)
    monkeypatch.setattr(definitions, "served_definition", lambda *_: None)
    monkeypatch.setattr(definitions, "dataset_body", lambda *_, **__: dict(body))
    runtime = SimpleNamespace(
        store=SimpleNamespace(transaction=lambda **_: nullcontext()),
        request_scope=nullcontext,
        definition_deps=lambda: SimpleNamespace(code_index=None),
    )
    request = {"base": _DATASET, "whole": {"axis": "recipient"}}

    response = definitions._post(runtime, request, {})  # type: ignore[arg-type]

    answer = json.loads(response.body)
    assert (response.status_code, answer.get("whole")) == (status, whole)
    assert schema_errors("Dataset", answer) == []


@pytest.mark.parametrize(
    ("window", "coverage"),
    [
        (TimeWindow(end_year=2015), None),
        (TimeWindow(start_year=2010, end_year=2015), {"from": 2010, "to": 2015}),
    ],
    ids=["open-start", "closed"],
)
def test_an_option_of_a_half_open_window_states_no_coverage(window, coverage) -> None:
    """A place whose one observation has a date with no year in it has data under a range, and
    its coverage states the range's own years, so a range with no start leaves one year."""
    no_year = Facet(
        obs_count=1,
        earliest_date="undated",
        latest_date="undated",
        facet_id="f",
        provenance_id="p",
        dates=("undated",),
        values=(1.0,),
    )
    plan = plan_standard(
        {("sv", "country/KEN"): [no_year]},
        share_latest_year=False,
        members=["sv"],
        years=confirming_years(DateRequest(window=window, latest=False)),
        places=("country/KEN",),
        deadline=None,
        declared={},
    )
    option = SlotOption(
        value=SlotValue(ref=GraphRef(ref="country/KEN", label="Kenya"), value_kind="entity"),
        coverage=answer_coverage(plan, CoverageForm()),
    )
    assert option.coverage is not None and option.coverage.has_data

    item = options._item(option, [], with_counts=False)

    assert item.get("coverage", "absent") == (coverage or "absent")
    assert schema_errors("OptionEntity", {"kind": "entity", **item}) == []


@pytest.mark.parametrize(("start_year", "end_year"), [(2020, 2026), (2028, None)])
def test_the_end_of_an_open_window_is_null_when_it_starts_after_the_clock_year(
    start_year, end_year
) -> None:
    window = requested_window({"kind": "range", "start_year": start_year}, clock_year=2026)
    years = {"start_year": window.start_year, "end_year": window.end_year}
    assert years["end_year"] == end_year

    release = "a" * 64
    body = {
        "id": f"cv_{'0' * 32}",
        "dataset": {"id": _DATASET, "href": f"/v2/datasets/{_DATASET}"},
        "built_at": "2026-12-16T12:00:00Z",
        "cite_as": f"https://developmentfinance.org/v/cv_{'0' * 32}",
        "rows_sha256": "0" * 64,
        "coverage": {"from": 2028, "to": 2030, "series": 1, "rows": 3},
        "series": [],
        "series_total": 0,
        "files": {},
        "retention": "kept",
        "trace": trace_facts({}, release=release, sources=[], window=years),
    }
    assert schema_errors("VersionFacts", body) == []
