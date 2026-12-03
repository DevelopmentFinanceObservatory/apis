"""Every Graph route that refuses binds the code registry endpoint it serves, and every exemplar a
Graph door declares goes out at the status the registry gives its code on that endpoint.

A code the platform owns for every surface, such as `timeout`, is mapped on `platform.any`, so
an endpoint that maps no status of its own for it takes that one.
"""

from __future__ import annotations

import pytest

from dfo_platform.codes import bound_registry_endpoint
from dfo_platform.doors import DoorContribution
from graph_api.app import graph_surface
from graph_api.doors.members import build_members_door
from graph_api.doors.node import build_node_door
from graph_api.doors.resolve import build_resolve_door
from graph_api.doors.schema import build_schema_door
from graph_api.doors.sources import build_sources_door
from tests.code_registry import (
    problem_statuses,
    registered_endpoints,
    registered_status_codes,
    unbound_routes,
)

from .conftest import FakeGraphNodeReader

# Routes that serve no registry endpoint: they refuse only with platform codes.
_UNBOUND_PATHS = frozenset(
    {
        "/api/graph/healthz",
        "/api/graph/capabilities",
        "/api/graph/json-schema",
        "/api/graph/sources",
        "/api/graph/schema",
        "/api/graph/schema/terms",
        "/api/graph/schema/terms/un_system",
        "/api/graph/schema/usage",
        "/api/graph/schema/usage/base",
        "/api/graph/schema/usage/un_system",
        "/api/graph/schema/search",
        "/api/graph/schema/check",
    }
)


@pytest.fixture(scope="module")
def doors() -> tuple[DoorContribution, ...]:
    return build_resolve_door(), build_sources_door(), build_members_door(), build_node_door()


def _statuses(code: str, endpoint: str) -> set[int]:
    """The statuses the registry gives `code` on `endpoint`'s problem details, or on
    `platform.any`'s when `endpoint` maps none."""
    return problem_statuses(code, endpoint) or problem_statuses(code, "platform.any")


def test_every_graph_route_binds_the_registry_endpoint_it_serves():
    """The surface binds every Graph endpoint the registry maps, each to a route it serves, and
    leaves only the routes in `_UNBOUND_PATHS` unbound."""
    surface = graph_surface(graph=FakeGraphNodeReader())
    registered = registered_endpoints("graph.")

    assert set(surface.registry_endpoints.values()) == registered
    assert {path for _, path in unbound_routes(surface)} == _UNBOUND_PATHS


def test_every_graph_exemplar_goes_out_at_its_registered_status(doors):
    """Each exemplar is classified by its own door with each of the door's endpoints bound, and
    goes out at the one status the registry gives its code there. Its code is mapped on at least
    one endpoint the door serves."""
    disagreements: set[tuple[str, str, str, int]] = set()
    unmapped: set[tuple[str, str]] = set()
    for door in doors:
        endpoints = set(door.registry_endpoints.values())
        assert endpoints, door.router.routes
        for exemplar in door.exception_exemplars:
            mapped = False
            for endpoint in sorted(endpoints):
                with bound_registry_endpoint(endpoint):
                    spec = door.classify(exemplar)
                if spec is None:
                    continue
                statuses = _statuses(spec.code, endpoint)
                if not statuses:
                    continue
                mapped = True
                if statuses != {spec.status}:
                    disagreements.add(
                        (type(exemplar).__qualname__, endpoint, spec.code, spec.status)
                    )
            if not mapped and door.classify(exemplar) is not None:
                unmapped.add((type(exemplar).__qualname__, ",".join(sorted(endpoints))))
    assert sorted(disagreements) == []
    assert sorted(unmapped) == []


def test_the_schema_node_route_serves_every_code_its_endpoint_maps_and_no_other():
    """Each exemplar the schema door declares for `graph.schema_node`, classified by the surface
    with that endpoint bound as a request binds it, goes out at a code and status the registry
    maps there, and every pair mapped there has an exemplar. The endpoint has one route,
    `GET /api/graph/schema/node/{dcid}`."""
    surface = graph_surface(graph=FakeGraphNodeReader())
    door = build_schema_door()
    (endpoint,) = door.endpoint_exemplars
    served: set[tuple[str, int]] = set()
    for exemplar in door.endpoint_exemplars[endpoint]:
        with bound_registry_endpoint(endpoint):
            spec = surface.classify(exemplar)
        assert spec is not None, repr(exemplar)
        served.add((spec.code, spec.status))
    assert served == registered_status_codes(endpoint)
