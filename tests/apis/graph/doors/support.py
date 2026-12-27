"""Clients and contention probes for the public Graph rollback tests."""

from __future__ import annotations

import contextvars
import threading
from collections.abc import Callable

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_apis.graph.app import graph_surface
from dfo_apis.graph.operations.schema_search import IndicatorResolver
from dfo_apis.graph.schema.node_view import NodeViewReader
from dfo_apis.graph.schema.un_terms import UnTermsReader
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.materialise.facets.facet_profile import ProfileGraphReader
from dfo_data_tools.materialise.reads.place_scope import AvailabilityReader
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.web.app import create_app
from tests.apis.graph.conftest import FakeGraphNodeReader, wait_until


def make_app(
    *,
    graph: FakeGraphNodeReader | None = None,
    resolver: EntityResolver | None = None,
    node_pool_size: int | None = None,
    coverage: object | None = None,
    profile_graph: ProfileGraphReader | None = None,
    availability: AvailabilityReader | None = None,
    un_graph: UnTermsReader | None = None,
    un_generation: GenerationProvider | None = None,
    view_graph: NodeViewReader | None = None,
    un_view_graph: NodeViewReader | None = None,
    indicators: IndicatorResolver | None = None,
) -> FastAPI:
    if graph is None:
        graph = FakeGraphNodeReader()
    return create_app(
        [
            graph_surface(
                graph=graph,
                resolver=resolver,
                node_pool_size=node_pool_size,
                coverage=coverage,
                profile_graph=profile_graph,
                availability=availability,
                un_graph=un_graph,
                un_generation=un_generation,
                view_graph=view_graph,
                un_view_graph=un_view_graph,
                indicators=indicators,
            )
        ]
    )


def make_client(
    *,
    graph: FakeGraphNodeReader | None = None,
    resolver: EntityResolver | None = None,
    node_pool_size: int | None = None,
    coverage: object | None = None,
    profile_graph: ProfileGraphReader | None = None,
    availability: AvailabilityReader | None = None,
    un_graph: UnTermsReader | None = None,
    un_generation: GenerationProvider | None = None,
    view_graph: NodeViewReader | None = None,
    un_view_graph: NodeViewReader | None = None,
    indicators: IndicatorResolver | None = None,
) -> TestClient:
    return TestClient(
        make_app(
            graph=graph,
            resolver=resolver,
            node_pool_size=node_pool_size,
            coverage=coverage,
            profile_graph=profile_graph,
            availability=availability,
            un_graph=un_graph,
            un_generation=un_generation,
            view_graph=view_graph,
            un_view_graph=un_view_graph,
            indicators=indicators,
        ),
        raise_server_exceptions=False,
    )


def queued_dcp_reads(client: TestClient) -> int:
    """Count the reads waiting for a worker in the running surface's DCP-read executor."""
    return client.app.state.graph_deps.dcp_executor._work_queue.qsize()


def send_past_a_full_pool(
    client: TestClient,
    send: Callable[[], httpx.Response],
    *,
    entered: threading.Event,
    release: threading.Event,
) -> list[httpx.Response]:
    """Send two concurrent requests through a one-worker pool whose reader blocks on `release`.

    The first request's read takes the worker. Once the second request is queued behind it,
    or has already answered, release the reader and return both responses in send order.
    """
    responses: list[httpx.Response | None] = [None, None]

    def send_into(slot: int) -> None:
        responses[slot] = send()

    first = threading.Thread(target=contextvars.copy_context().run, args=(send_into, 0))
    first.start()
    assert entered.wait(timeout=5.0), "the first request never reached the blocking read"
    second = threading.Thread(target=contextvars.copy_context().run, args=(send_into, 1))
    second.start()
    wait_until(lambda: queued_dcp_reads(client) == 1 or responses[1] is not None)
    release.set()
    first.join(timeout=5.0)
    second.join(timeout=5.0)
    assert all(response is not None for response in responses), "a request never returned"
    return [response for response in responses if response is not None]
