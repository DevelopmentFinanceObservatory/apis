"""Tests code catalogue merging, registry lookups, and unknown-code responses."""

from __future__ import annotations

import pytest
from dfo_spec_kit.registry import REGISTRY
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_apis.app import all_surfaces
from dfo_apis.contract import code_rules, warning_codes
from dfo_data_tools.platform.web import refusal
from dfo_data_tools.platform.web.app import create_app
from dfo_data_tools.platform.wire.codes import (
    PLATFORM_CODE_CATALOGUE,
    CodeCollision,
    merge_catalogues,
)


def test_merge_disjoint_catalogues():
    a = {"code_a": ("Code A", "detail a")}
    b = {"code_b": ("Code B", "detail b")}
    merged = merge_catalogues(a, b)
    assert merged == {"code_a": ("Code A", "detail a"), "code_b": ("Code B", "detail b")}


def test_merge_raises_on_duplicate_code_with_differing_entries():
    a = {"dup": ("Title A", "detail a")}
    b = {"dup": ("Title B", "detail b")}
    with pytest.raises(CodeCollision) as exc_info:
        merge_catalogues(a, b)
    assert "dup" in str(exc_info.value)


def test_merge_raises_on_duplicate_code_even_with_identical_entries():
    a = {"dup": ("Same Title", "same detail")}
    b = {"dup": ("Same Title", "same detail")}
    with pytest.raises(CodeCollision) as exc_info:
        merge_catalogues(a, b)
    assert "dup" in str(exc_info.value)


def test_merge_with_no_catalogues_is_empty():
    assert merge_catalogues() == {}


def test_platform_code_catalogue_entries_are_non_empty_lower_snake_case_pairs():
    assert PLATFORM_CODE_CATALOGUE  # non-empty registry
    for code, entry in PLATFORM_CODE_CATALOGUE.items():
        assert code == code.lower()
        assert " " not in code
        assert code.strip("_") == code  # no leading/trailing underscore
        assert code.replace("_", "").isalnum()
        assert isinstance(entry, tuple)
        assert len(entry) == 2
        title, detail = entry
        assert isinstance(title, str) and title
        assert isinstance(detail, str) and detail


@pytest.fixture(scope="module")
def app() -> FastAPI:
    return create_app(all_surfaces())


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def test_an_answer_refusal_resolves_with_no_title(client: TestClient):
    """`entity_not_resolved` is in no surface's catalogue, so its title and detail are null."""
    resp = client.get("/codes/entity_not_resolved")
    assert resp.status_code == 200
    assert resp.json() == {
        "code": "entity_not_resolved",
        "classification": "refusal",
        "definition": REGISTRY["entity_not_resolved"].definition,
        "mappings": [{"endpoint": "v2", "channel": "answer_refusal", "http_status": None}],
        "title": None,
        "detail": None,
    }


def test_a_code_in_both_sources_resolves_with_every_field(client: TestClient):
    resp = client.get("/codes/request_invalid")
    assert resp.status_code == 200
    body = resp.json()
    assert body["classification"] == "refusal"
    assert body["title"]
    assert body["detail"]
    assert {"endpoint": "v2", "channel": "problem_details", "http_status": 400} in body["mappings"]


@pytest.mark.parametrize("code", ["this_code_exists_nowhere", "unsupported_schema_version"])
def test_a_code_with_no_registry_entry_is_404_code_not_found(client: TestClient, code: str):
    """A catalogue's title alone does not make a code resolve."""
    resp = client.get(f"/codes/{code}")
    assert resp.status_code == 404
    assert resp.json()["code"] == "code_not_found"


def test_a_code_of_v2_alone_has_a_page(client: TestClient):
    """A `/v2` problem's `type` links to it."""
    code = "derive_step_invalid"
    assert {m.endpoint for m in REGISTRY[code].mappings} == {"v2"}
    resp = client.get(f"/codes/{code}")
    assert (resp.status_code, resp.json()["code"]) == (200, code)


@pytest.mark.parametrize("code", sorted(REGISTRY.codes))
def test_every_registry_code_resolves(client: TestClient, code: str):
    resp = client.get(f"/codes/{code}")
    assert resp.status_code == 200
    assert resp.json()["code"] == code


def test_every_code_the_v2_contract_and_the_platform_answer_has_an_entry():
    """No answer states a code the registry lacks. `/v2` refuses with `code_rules` and warns with
    `warning_codes`, and the platform answers every request no `/v2` route takes."""
    platform = {
        *refusal.STATUS_CODE_MAP.values(),
        refusal.CLIENT_ERROR_FALLBACK_CODE,
        refusal.SERVER_ERROR_FALLBACK_CODE,
        refusal.TIMEOUT_DEFAULT.code,
        refusal.UNHANDLED_DEFAULT.code,
        refusal.CODE_NOT_FOUND_DEFAULT.code,
    }
    assert (platform | set(code_rules()) | set(warning_codes())) - REGISTRY.codes == set()
