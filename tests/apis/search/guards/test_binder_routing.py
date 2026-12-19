"""A request routes to its binder once, in `core`, and every part binds through that one.
The app refuses to start when the configured binder asks Jev without a key."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import SecretStr

from dfo_apis.search.binding import binder_choice
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.models.doors.request import ParsedEntity, ParsedInput, ParsedPart
from dfo_apis.search.runtime import config
from search.engine import app, core
from tests.apis.search.support._harness import make_request, offline_resolve

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SRC = Path(__file__).parents[4] / "src"
_BINDERS = _SRC / "dfo_apis" / "search" / "binding" / "binders"


def _configured_binder_callers() -> list[str]:
    """The source files outside `binders/` that call `configured_binder`."""
    return [
        str(path.relative_to(_SRC))
        for path in sorted(_SRC.rglob("*.py"))
        if _BINDERS not in path.parents
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path)))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "configured_binder"
    ]


def test_only_core_routes_a_request_to_its_binder():
    assert _configured_binder_callers() == ["search/engine/core.py"]


class _CountingBinder(GeminiBinder):
    """Counts its binds in a list its shallow copies share."""

    def __init__(self) -> None:
        self.bound: list[object] = []

    @property
    def binds(self) -> int:
        return len(self.bound)

    async def bind(self, request, *, llm):
        self.bound.append(request)
        return await super().bind(request, llm=llm)


def test_the_request_routes_once_and_its_parts_bind_through_that_binder(monkeypatch):
    routed: list[str | None] = []
    binder = _CountingBinder()

    def route(query: str | None) -> GeminiBinder:
        routed.append(query)
        return binder

    monkeypatch.setattr(core, "configured_binder", route)

    response = offline_resolve(make_request("fertility rate in Kenya"))

    assert response.status == "definite"
    assert routed == ["fertility rate in Kenya"]
    assert binder.binds == 1


def test_a_parsed_request_routes_on_its_parts_whatever_raw_query_it_echoes():
    def parsed(variable: str, raw_query: str | None) -> ParsedInput:
        part = ParsedPart(variable_text=variable, entities=[ParsedEntity(text="Kenya")])
        return ParsedInput(parts=[part], raw_query=raw_query)

    routed = {
        core._routing_text(parsed("fertility rate", raw_query))
        for raw_query in ("fertility rate in Kenya", "births per woman, Kenya", None)
    }

    assert len(routed) == 1
    assert core._routing_text(parsed("life expectancy", None)) not in routed


def test_the_gemini_binder_keys_as_before_the_routing(search_settings):
    """Under `binder="gemini"` the request routes to the Gemini binder, whose name and
    model are the ones the response cache key held before the routing."""
    search_settings(binder="gemini")
    binder = binder_choice.configured_binder("fertility rate in Kenya")

    assert (binder.name, binder.model, binder.reads_query_text) == (
        "gemini",
        config.settings().engine_model,
        False,
    )


def test_the_default_binder_is_jev_and_refuses_to_start_without_a_key(monkeypatch):
    """With no SEARCH_BINDER the app binds on Jev, as dfo-dev and dfo-prod do, and without
    TYPESAFE_API_KEY it refuses to start."""
    monkeypatch.delenv("SEARCH_BINDER", raising=False)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    defaults = config.SearchSettings()
    assert defaults.binder == "jev"
    monkeypatch.setattr(config, "SETTINGS", defaults)

    with pytest.raises(RuntimeError, match="TYPESAFE_API_KEY"):
        app.search_surface()


@pytest.mark.parametrize("binder", ["jev", "shadow"])
def test_the_app_refuses_to_start_a_jev_binder_without_a_key(search_settings, binder):
    search_settings(binder=binder)

    with pytest.raises(RuntimeError, match="TYPESAFE_API_KEY"):
        app.search_surface()


@pytest.mark.parametrize(("binder", "key"), [("gemini", ""), ("jev", "key"), ("shadow", "key")])
def test_the_key_check_passes_a_binder_that_has_what_it_needs(monkeypatch, binder, key):
    update = {"binder": binder, "jev_api_key": SecretStr(key)}
    monkeypatch.setattr(config, "SETTINGS", config.settings().model_copy(update=update))

    app._require_jev_key()
