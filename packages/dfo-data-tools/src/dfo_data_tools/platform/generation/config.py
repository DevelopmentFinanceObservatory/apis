"""Graph-generation settings, validated at import."""

from __future__ import annotations

from typing import Self

from pydantic import Field, ValidationError, model_validator
from pydantic_settings import BaseSettings

from dfo_data_tools.platform.runtime.config import env_validation_error_message


class GraphGenerationSettings(BaseSettings):
    # At most a day, the lifetime of the UN backend's generation, as our caches also hold UN
    # answers.
    cache_max_age_seconds: int = Field(
        default=86_400, ge=1, le=86_400, alias="GRAPH_CACHE_MAX_AGE_SECONDS"
    )

    # Shorter, as an unknown generation gives no invalidation signal.
    cache_unknown_generation_max_age_seconds: int = Field(
        default=3_600, ge=1, alias="GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS"
    )

    # `projects/<p>/locations/<r>/services/<s>`. A malformed name gives an unknown generation.
    generation_service: str = Field(default="", alias="DFO_GRAPH_GENERATION_SERVICE")

    # Takes precedence over the Cloud Run service.
    generation: str = Field(default="", alias="DFO_GRAPH_GENERATION")

    # Take the token from the bound release, so no stamp polls the Admin API.
    generation_follows_release: bool = Field(
        default=False, alias="DFO_GRAPH_GENERATION_FOLLOWS_RELEASE"
    )

    @model_validator(mode="after")
    def _check_lifetimes(self) -> Self:
        if self.cache_unknown_generation_max_age_seconds > self.cache_max_age_seconds:
            raise ValueError(
                "invalid env vars: GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS "
                f"({self.cache_unknown_generation_max_age_seconds}) must be <= "
                f"GRAPH_CACHE_MAX_AGE_SECONDS ({self.cache_max_age_seconds})"
            )
        return self


try:
    _settings = GraphGenerationSettings()
except ValidationError as exc:
    raise ValueError(env_validation_error_message(exc, env_prefix="")) from exc

GRAPH_CACHE_MAX_AGE_SECONDS: int = _settings.cache_max_age_seconds
GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS: int = (
    _settings.cache_unknown_generation_max_age_seconds
)
DFO_GRAPH_GENERATION_SERVICE: str = _settings.generation_service
DFO_GRAPH_GENERATION: str = _settings.generation
DFO_GRAPH_GENERATION_FOLLOWS_RELEASE: bool = _settings.generation_follows_release
