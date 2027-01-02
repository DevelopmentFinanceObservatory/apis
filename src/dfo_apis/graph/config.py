"""Graph settings. Defaults are read at import, so tests can build an injected surface offline, and
live-reader settings are checked at startup.
"""

from __future__ import annotations

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    UN_BASE_URL,
    UN_BASE_URL_ENV,
)
from dfo_data_tools.platform.runtime.config import env_validation_error_message


class _GraphDefaults(BaseSettings):
    """Safe-default settings read and validated once at import."""

    model_config = SettingsConfigDict(env_prefix="GRAPH_")

    node_pool_size: int = Field(default=4, ge=1)

    # A running worker thread outlives this wait, which includes queue time.
    resolve_timeout_seconds: int = Field(default=30, ge=1)

    node_timeout_seconds: int = Field(default=10, ge=1)

    schema_check_timeout_seconds: int = Field(default=30, ge=1)

    provenance_doc_cache_size: int = Field(default=512, ge=1)

    node_entry_cache_size: int = Field(default=2048, ge=1)

    sdmx_timeout_seconds: int = Field(default=30, ge=1)


try:
    _defaults = _GraphDefaults()
except ValidationError as exc:
    raise ValueError(env_validation_error_message(exc, env_prefix="GRAPH_")) from exc

GRAPH_NODE_POOL_SIZE: int = _defaults.node_pool_size
GRAPH_RESOLVE_TIMEOUT_SECONDS: int = _defaults.resolve_timeout_seconds
GRAPH_NODE_TIMEOUT_SECONDS: int = _defaults.node_timeout_seconds
GRAPH_SCHEMA_CHECK_TIMEOUT_SECONDS: int = _defaults.schema_check_timeout_seconds
GRAPH_PROVENANCE_DOC_CACHE_SIZE: int = _defaults.provenance_doc_cache_size
GRAPH_NODE_ENTRY_CACHE_SIZE: int = _defaults.node_entry_cache_size
GRAPH_SDMX_TIMEOUT_SECONDS: int = _defaults.sdmx_timeout_seconds

DCP_QUEUE_WAIT_WARN_SECONDS: float = 1.0

# Schema checks run apart from the shared DCP-read workers. A check past this answers a retryable
# 503.
GRAPH_SCHEMA_CHECK_CONCURRENCY: int = 2

SCHEMA_FLIGHT_TIMEOUT_SECONDS: float = 60.0


class GraphSettings(BaseSettings):
    """Live-reader settings validated in the surface lifespan. An empty DCP URL fails there.
    `un_base_url` is the UN System Data Commons API root, which serves `undata/` dcids, read
    from `UN_GRAPH_BASE_URL` like every other surface's."""

    model_config = SettingsConfigDict(env_prefix="GRAPH_")

    dcp_base_url: str = Field(min_length=1)
    dcp_token: str = ""
    un_base_url: str = Field(default=UN_BASE_URL, min_length=1, validation_alias=UN_BASE_URL_ENV)

    @classmethod
    def from_env(cls) -> GraphSettings:
        try:
            return cls()
        except ValidationError as exc:
            raise ValueError(env_validation_error_message(exc, env_prefix="GRAPH_")) from exc
