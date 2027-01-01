from __future__ import annotations

import pytest

import dfo_apis.app as dfo_apis_app
from dfo_apis.app import deployed_surfaces
from search.engine.app import search_surface
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM


def _fake_search_surface(**kwargs: object):
    # Fake Search clients, so no credentials or network are needed.
    return search_surface(
        graph=FakeGraph(),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )


@pytest.fixture(autouse=True)
def _stub_search_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dfo_apis_app, "search_surface", _fake_search_surface)


@pytest.fixture(autouse=True)
def _clear_other_surface_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DFO_DATASETS_SURFACE", raising=False)
    monkeypatch.delenv("DFO_GRAPH_SURFACE", raising=False)


@pytest.mark.parametrize(
    "value",
    (
        pytest.param("0", id="zero"),
        pytest.param("false", id="false"),
        pytest.param("False", id="title-false"),
        pytest.param("yes", id="yes"),
        pytest.param("on", id="on"),
        pytest.param("", id="empty"),
        pytest.param(None, id="unset"),
    ),
)
def test_non_truthy_or_unset_value_omits_the_presentation_surface(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("DFO_PRESENTATION_SURFACE", raising=False)
    else:
        monkeypatch.setenv("DFO_PRESENTATION_SURFACE", value)
    assert [s.name for s in deployed_surfaces()] == ["search"]
