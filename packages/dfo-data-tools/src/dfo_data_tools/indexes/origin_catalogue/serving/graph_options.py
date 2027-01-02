from __future__ import annotations

import os
from collections.abc import Callable
from typing import Final, TypedDict, Unpack

import httpx

from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import CapErrorFactory, ReadErrorFactory
from dfo_data_tools.indexes.origin_catalogue.serving.graph import OriginGraphClient
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import (
    UN_OBSERVATION_GET_URL_BUDGET_BYTES,
    UN_TYPE_ARC_CHUNK_SIZE,
    UnAvailabilityClient,
    UnGeneration,
)
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION

__all__ = [
    "ARCS_CACHE_SIZE",
    "DUPLICATE_LONE_NODE_READS_ENV",
    "LABEL_TYPE_CACHE_SIZE",
    "OBS_CACHE_SIZE",
    "OBS_PROPERTIES_CACHE_SIZE",
    "UN_BASE_URL",
    "UN_BASE_URL_ENV",
    "UN_DUPLICATE_LONE_NODE_READS_ENV",
    "GraphClientOptions",
    "build_graph_client",
    "duplicate_lone_node_reads_from_env",
]


UN_BASE_URL: Final[str] = "https://unsd-datacommons.gcp.un-icc.cloud/core/api"

UN_BASE_URL_ENV: Final[str] = "UN_GRAPH_BASE_URL"
"""The catalogue job records UN rows and refused places from the deployment it read, so serving must
read the same one.
"""


DUPLICATE_LONE_NODE_READS_ENV: Final[str] = "GRAPH_DUPLICATE_LONE_NODE_READS"

UN_DUPLICATE_LONE_NODE_READS_ENV: Final[str] = "UN_GRAPH_DUPLICATE_LONE_NODE_READS"


def duplicate_lone_node_reads_from_env(name: str) -> bool:
    """Missing, empty or `false` disables it, `true` enables it, and other values raise."""
    value = os.environ.get(name, "").strip().lower()
    if value in ("", "false"):
        return False
    if value == "true":
        return True
    raise ValueError(f"{name} must be true or false, got {value!r}")


LABEL_TYPE_CACHE_SIZE: Final[int] = 50_000

ARCS_CACHE_SIZE: Final[int] = 4096

OBS_PROPERTIES_CACHE_SIZE: Final[int] = 5000

OBS_CACHE_SIZE: Final[int] = 512


class GraphClientOptions(TypedDict, total=False):
    """`dfo_data_tools.datacommons.graph.client.GraphClient` settings shared by both backends. An omitted
    key keeps `GraphClient`'s default."""

    timeout: float
    transport: httpx.BaseTransport
    user_agent: str
    max_attempts: int
    timer: Callable[[], float]
    node_arc_call_concurrency: int
    node_arc_total_concurrency: int
    label_cache_size: int
    type_cache_size: int
    arcs_cache_size: int
    obs_properties_cache_size: int
    observation_properties_flight_timeout_s: float
    obs_cache_size: int
    single_value_cache_enabled: bool
    read_error_cls: ReadErrorFactory
    deadline_error_cls: ReadErrorFactory
    cap_error_cls: CapErrorFactory


def build_graph_client(
    *,
    base_url: str,
    token: str | None,
    generation: GenerationProvider = UNKNOWN_GENERATION,
    un_base_url: str = UN_BASE_URL,
    un_observation_get_url_budget_bytes: int = UN_OBSERVATION_GET_URL_BUDGET_BYTES,
    un_availability: UnAvailabilityClient | None = None,
    duplicate_lone_node_reads: bool | None = None,
    un_duplicate_lone_node_reads: bool | None = None,
    **options: Unpack[GraphClientOptions],
) -> OriginGraphClient:
    """Build the origin client. The UN backend sends no token. `None` for a duplicate-reads option
    reads its environment variable.
    """
    if duplicate_lone_node_reads is None:
        duplicate_lone_node_reads = duplicate_lone_node_reads_from_env(
            DUPLICATE_LONE_NODE_READS_ENV
        )
    if un_duplicate_lone_node_reads is None:
        un_duplicate_lone_node_reads = duplicate_lone_node_reads_from_env(
            UN_DUPLICATE_LONE_NODE_READS_ENV
        )
    ours = GraphClient(
        base_url=base_url,
        token=token,
        generation=generation,
        duplicate_lone_node_reads=duplicate_lone_node_reads,
        **options,
    )
    try:
        un = GraphClient(
            base_url=un_base_url,
            un_system=True,
            generation=UnGeneration(),
            observation_get_url_budget_bytes=un_observation_get_url_budget_bytes,
            type_arc_chunk_size=UN_TYPE_ARC_CHUNK_SIZE,
            duplicate_lone_node_reads=un_duplicate_lone_node_reads,
            **options,
        )
    except BaseException:
        ours.close()
        raise
    return OriginGraphClient(ours=ours, un=un, un_availability=un_availability)
