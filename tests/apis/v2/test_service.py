"""Routes 1 and 2, the packaged contract, and the cache-class validators they answer with."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from dfo_apis.contract import openapi_bytes
from dfo_apis.datasets.analysis.runner.requests import DEFAULT_MAX_NODES
from dfo_apis.datasets.runtime.config import Grant
from dfo_apis.search.runtime.config import settings as search_settings
from dfo_apis.v2.callers import Tier
from dfo_apis.v2.limits.ledger import (
    BUILD_CLASS,
    _daily_scale,
    daily_limit,
    tier_limits,
)
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.service import CATALOGUE_PATH, ServedRelease
from dfo_data_tools.release.serving.service import get_release_service, release_release_service
from scripts.sync_v2_openapi import PACKAGED, SOURCE, render
from tests.apis.v2.support import contract, schema_errors
from tests.service_accounts import granting, service_headers

RELEASE = "4dcb3e917e70ff659a37e00d544cb1f6e4086fb9acef3613d10849ccf57aa5f8"
SHORT = contract()["components"]["headers"]["CacheShort"]["schema"]["const"]


def _client(release_id: str | None = RELEASE) -> TestClient:
    return TestClient(build_v2_app([RouteGroup.SERVICE], release_id=lambda: release_id))


def test_the_packaged_contract_is_the_repository_contract() -> None:
    """Run `scripts/sync_v2_openapi.py` after editing `contract/v2/openapi.yaml`."""
    assert PACKAGED.read_text(encoding="utf-8") == render(SOURCE.read_text(encoding="utf-8"))
    assert openapi_bytes() == PACKAGED.read_bytes()


_AT = "/components/schemas/S/properties/t"


@pytest.mark.parametrize(
    ("schema", "fault"),
    [
        (
            "{ type: string, description: The words, as written. }",
            f"{_AT}/as written.: not a schema keyword",
        ),
        ("{ type: string, maxLength: }", f"{_AT}/maxLength: null"),
        ("{ type: string, description: { a: b } }", f"{_AT}/description: not a string"),
        (
            '{ type: string, description: "The words, as written.", x-note: n, enum: [a, null] }',
            None,
        ),
    ],
    ids=["unquoted-comma", "null", "description-object", "quoted"],
)
def test_the_contract_refuses_a_schema_member_that_is_no_keyword(
    schema: str, fault: str | None
) -> None:
    source = (
        f"openapi: 3.1.0\ncomponents:\n  schemas:\n    S:\n      properties:\n        t: {schema}\n"
    )
    if fault is None:
        assert render(source)
        return
    with pytest.raises(ValueError, match="malformed members") as refused:
        render(source)
    assert fault in str(refused.value).splitlines()


def test_the_service_document_names_the_release_and_the_contract_figures() -> None:
    response = _client().get("/v2")
    assert response.status_code == 200
    assert response.headers["cache-control"] == SHORT
    document = response.json()
    assert document["release"] == RELEASE
    assert document["stability"] == "preview"
    data_route = contract()["paths"]["/v2/datasets/{id}/versions/{cv}/data"]["get"]
    (format_parameter,) = [p for p in data_route["parameters"] if p.get("name") == "format"]
    assert document["formats"] == format_parameter["schema"]["enum"]
    assert document["caps"]["question_characters"] == search_settings().max_query_chars
    # The engine refuses a tree of more nodes.
    assert document["caps"]["derive_nodes"] == DEFAULT_MAX_NODES
    assert document["caps"]["json_depth"] == contract()["x-input-bounds"]["json_depth"]
    assert set(document["limits"]) == {
        "anonymous",
        "signed-in",
        "first-party",
        "answer_parts",
        "series_page",
        "scope_option_id",
    }
    assert (document["limits"]["answer_parts"], document["limits"]["series_page"]) == (32, 500)
    assert re.fullmatch(document["limits"]["scope_option_id"], "flow_scope:inclusive")
    assert document["limits"]["anonymous"] == contract()["x-limits"]["anonymous"]
    assert document["deprecations"] == []
    assert schema_errors("ServiceDocument", document) == []


def test_the_service_document_lists_the_operations_under_notice_with_an_end_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notice = {"deprecated_at": "2027-01-10T00:00:00Z", "sunset_at": "2027-02-09T00:00:00Z"}
    monkeypatch.setenv(
        "V1_ROUTE_NOTICES",
        json.dumps({"share-writes": notice, "graph": {"deprecated_at": notice["deprecated_at"]}}),
    )

    document = _client().get("/v2").json()

    entries = {(entry["method"], entry["href"]): entry for entry in document["deprecations"]}
    shares = "/api/v1/presentation/shares"
    assert entries.keys() == {
        ("GET", "/api/v1/presentation/share-sample"),
        ("POST", shares),
        ("PUT", f"{shares}/{{id}}"),
        ("DELETE", f"{shares}/{{id}}"),
        ("PUT", f"{shares}/{{id}}/import"),
        ("POST", f"{shares}/{{id}}/snapshot"),
    }
    assert entries["DELETE", f"{shares}/{{id}}"] == {
        "href": f"{shares}/{{id}}",
        "method": "DELETE",
        **notice,
        "replacement": "/v2/components/{id}",
    }
    assert "replacement" not in entries["POST", shares]
    assert schema_errors("ServiceDocument", document) == []


@pytest.mark.parametrize(
    "notices",
    [
        {"shares": {"deprecated_at": "2027-01-10T00:00:00Z"}},
        {"graph": {"deprecated_at": "2027-01-10T00:00:00Z", "sunset_at": "2027-01-09T00:00:00Z"}},
        {"graph": {"deprecated_at": "2027-01-10T00:00:00"}},
    ],
)
def test_a_deployment_refuses_a_notice_it_cannot_announce(
    monkeypatch: pytest.MonkeyPatch, notices: dict[str, dict[str, str]]
) -> None:
    monkeypatch.setenv("V1_ROUTE_NOTICES", json.dumps(notices))
    with pytest.raises(ValidationError):
        _client()


def test_a_deployment_scales_its_daily_limits_alone_and_publishes_them(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setenv("DFO_V2_DAILY_LIMIT_SCALE", "100")
    for cached in (_daily_scale, tier_limits):
        cached.cache_clear()
        request.addfinalizer(cached.cache_clear)
    published = contract()["x-limits"]["anonymous"]
    served = _client().get("/v2").json()["limits"]["anonymous"]
    assert served["build"] == {
        "minute": published["build"]["minute"],
        "day": 100 * published["build"]["day"],
    }
    assert served["largest_build"] == published["largest_build"]
    assert daily_limit(Tier.ANONYMOUS, BUILD_CLASS) == served["build"]["day"]


@pytest.mark.parametrize("view", ["presentation", "unknown"])
def test_route_one_refuses_a_view_naming_the_parameter(view: str) -> None:
    refused = _client().get("/v2", params={"view": view})
    assert refused.status_code == 400
    assert (refused.json()["code"], refused.json()["parameter"]) == ("request_invalid", "view")


def test_the_first_party_catalogue_serves_the_renderers_catalogue_to_the_refresh_grant() -> None:
    from dfo_apis.presentation.components.selection import (
        CHART_PAYLOAD_BYTES,
        ROW_ENVELOPE_BYTES,
        ROW_LIMIT,
    )
    from dfo_apis.presentation.reads.release import release_document
    from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry

    principals = granting({"refresh": Grant.refresh, "pin": Grant.pin})
    v2 = build_v2_app(
        [RouteGroup.SERVICE],
        release_id=lambda: RELEASE,
        datasets=SimpleNamespace(principals=principals),
    )
    client = TestClient(v2)
    response = client.get(CATALOGUE_PATH, headers=service_headers("refresh"))
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    expected = release_document(BakedReleaseRegistry().pinned())
    expected["limits"] = {
        **expected["limits"],
        "MAX_COMPONENT_ROWS": ROW_LIMIT,
        "MAX_ENVELOPE_BYTES": ROW_ENVELOPE_BYTES,
        "MAX_CHART_PAYLOAD_BYTES": CHART_PAYLOAD_BYTES,
    }
    assert response.json() == expected
    assert expected["limits"] and expected["retry_modes"] and expected["intent_schemas_tolerant"]
    for headers, status, code in (
        ({}, 401, "unauthenticated"),
        (service_headers("pin"), 403, "forbidden"),
    ):
        refused = client.get(CATALOGUE_PATH, headers=headers)
        assert (refused.status_code, refused.json()["code"]) == (status, code), refused.text


def test_route_one_names_the_served_release_in_the_contract_grammar() -> None:
    release = hashlib.sha256(b"release").hexdigest()
    document = _client(release).get("/v2").json()
    assert document["release"] == release
    assert re.fullmatch(contract()["components"]["schemas"]["ReleaseId"]["pattern"], release)
    assert "release" not in _client(None).get("/v2").json()


def test_route_two_serves_the_contract_cut_to_the_mounted_operations() -> None:
    response = _client().get("/v2/openapi.json")
    assert response.status_code == 200
    assert response.headers["cache-control"] == SHORT
    assert response.headers["content-type"] == "application/json"
    served = response.json()
    assert served["paths"].keys() == {"/v2", "/v2/openapi.json"}
    assert served["paths"] == {path: contract()["paths"][path] for path in served["paths"]}
    assert served["tags"] == [{"name": "service"}]
    assert "ServiceDocument" in served["components"]["schemas"]
    assert "Answer" not in served["components"]["schemas"]
    cut = {"paths", "tags", "components"}
    assert {k: v for k, v in served.items() if k not in cut} == {
        k: v for k, v in contract().items() if k not in cut
    }


@pytest.mark.parametrize("path", ["/v2", "/v2/openapi.json"])
@pytest.mark.parametrize("form", ["{etag}", "W/{etag}", '"other", {etag}', "*"])
def test_a_matching_if_none_match_answers_not_modified(path: str, form: str) -> None:
    client = _client()
    etag = client.get(path).headers["etag"]
    assert etag.startswith('"')
    response = client.get(path, headers={"If-None-Match": form.format(etag=etag)})
    assert response.status_code == 304
    assert response.content == b""
    assert response.headers["etag"] == etag
    assert response.headers["cache-control"] == SHORT


def test_a_stale_if_none_match_answers_the_body() -> None:
    client = _client()
    etag = client.get("/v2").headers["etag"]
    moved = TestClient(
        build_v2_app(
            [RouteGroup.SERVICE],
            release_id=lambda: "8a40550636415936e5f8fa142a210a3c56c2eec6893ecb5cc96e60614b1fe43b",
        )
    ).get("/v2", headers={"If-None-Match": etag})
    assert moved.status_code == 200
    assert moved.headers["etag"] != etag


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH"])
@pytest.mark.parametrize("path", ["/v2", "/v2/openapi.json"])
def test_a_method_route_one_or_two_does_not_offer_is_not_allowed(method: str, path: str) -> None:
    response = _client().request(method, path)
    assert response.status_code == 405
    assert response.headers["allow"] == "GET, HEAD"
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["code"] == "method_not_allowed"


@pytest.mark.parametrize("path", ["/v2", "/v2/openapi.json"])
def test_head_answers_the_headers_of_the_get_with_no_body(path: str) -> None:
    client = _client()
    read, head = client.get(path), client.head(path)
    assert (head.status_code, head.content) == (200, b"")
    for name in ("etag", "cache-control", "content-type", "content-length"):
        assert head.headers[name] == read.headers[name]


def test_the_served_release_is_the_release_service_s() -> None:
    served = ServedRelease()
    service = get_release_service()

    async def read_inside_the_lifespan() -> str | None:
        async with served.lifespan(FastAPI()):
            return served.release_id()

    try:
        assert asyncio.run(read_inside_the_lifespan()) == service.snapshot().release_id
    finally:
        release_release_service(service)
    assert served.release_id() is None
