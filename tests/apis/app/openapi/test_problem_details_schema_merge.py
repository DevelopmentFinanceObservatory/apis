from __future__ import annotations

import os
from typing import Any

import pytest
from fastapi import APIRouter
from pydantic import BaseModel, Field, create_model

from dfo_apis.app import all_surfaces
from dfo_data_tools.platform.web.app import Surface, create_app, problem_details_component_schemas
from dfo_data_tools.platform.wire.problem import Cause


def _dummy_surface(*, prefix: str, response_model: type[BaseModel]) -> Surface:
    router = APIRouter()

    @router.get(f"{prefix}/thing", response_model=response_model)
    async def thing():  # pragma: no cover -- schema generation never calls this
        raise NotImplementedError

    return Surface(
        name="dummy",
        prefix=prefix,
        router=router,
        capability_version="v_dummy",
        codes={},
    )


def _different_cause_lookalike() -> type[BaseModel]:
    """Named `Cause` at class creation: pydantic bakes the `$defs` ref in then, so renaming
    afterwards would not collide.
    """
    return create_model("Cause", only_field=(str, Field()))


def test_identical_named_component_merges_without_raising():
    # The real `Cause` reaches the schema both through the route and through manual injection.
    app = create_app([_dummy_surface(prefix="/api/dummy", response_model=Cause)])
    schema = app.openapi()
    injected = problem_details_component_schemas()
    assert schema["components"]["schemas"]["Cause"] == injected["Cause"]


def test_genuinely_different_named_component_still_raises():
    app = create_app(
        [_dummy_surface(prefix="/api/dummy", response_model=_different_cause_lookalike())]
    )
    with pytest.raises(AssertionError, match="DIFFERENT shape"):
        app.openapi()


@pytest.fixture(scope="module")
def composed_schema() -> dict[str, Any]:
    for var in (
        "GRAPH_DCP_BASE_URL",
        "GRAPH_DCP_TOKEN",
        "GRAPH_NODE_POOL_SIZE",
        "GRAPH_RESOLVE_TIMEOUT_SECONDS",
        "GRAPH_NODE_TIMEOUT_SECONDS",
    ):
        os.environ.pop(var, None)
    app = create_app(all_surfaces())
    return app.openapi()


class TestProblemDetailsComponentsShareOneCanonicalShape:
    """No surface's model may stand in for the canonical `ProblemDetails` components."""

    def test_every_injected_name_matches_its_canonical_shape(self, composed_schema):
        injected = problem_details_component_schemas()
        schemas = composed_schema["components"]["schemas"]
        for name, expected in injected.items():
            assert schemas[name] == expected

    def test_cause_appears_exactly_once_and_is_shared(self, composed_schema):
        schemas = composed_schema["components"]["schemas"]
        assert "Cause" in schemas
        assert schemas["Cause"] == Cause.model_json_schema(
            ref_template="#/components/schemas/{model}"
        )
        problem_details_cause = schemas["ProblemDetails"]["properties"]["cause"]
        assert _refs_named(problem_details_cause, "Cause")


def _refs_named(node: object, name: str) -> bool:
    if isinstance(node, dict):
        if node.get("$ref") == f"#/components/schemas/{name}":
            return True
        return any(_refs_named(value, name) for value in node.values())
    if isinstance(node, list):
        return any(_refs_named(item, name) for item in node)
    return False
