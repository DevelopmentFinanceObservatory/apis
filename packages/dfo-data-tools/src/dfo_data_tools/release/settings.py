"""Graph release settings.

Settings validate at import. Invalid values raise `ValueError` with the offending variable name."""

from __future__ import annotations

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings

from dfo_data_tools.platform.runtime.config import env_validation_error_message


class GraphReleaseSettings(BaseSettings):
    # Order pointer moves by the `activation` the publisher writes into the pointer document.
    # Off, the order is the pointer object's storage generation, as before the field existed.
    activation_order: bool = Field(default=False, alias="DFO_GRAPH_RELEASE_ACTIVATION_ORDER")


try:
    _settings = GraphReleaseSettings()
except ValidationError as exc:
    raise ValueError(env_validation_error_message(exc, env_prefix="")) from exc

DFO_GRAPH_RELEASE_ACTIVATION_ORDER: bool = _settings.activation_order
