from __future__ import annotations

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ObservationSettings(BaseSettings):
    """Observation preview caps, read from `SEARCH_*` environment variables.

    Field names are the `SEARCH_` env var name lowercased with that prefix stripped.
    """

    model_config = SettingsConfigDict(env_prefix="SEARCH_", extra="forbid")

    # Overflow omits the whole preview, since a subset would misstate which members have data.
    obs_preview_max_pairs: int = 120

    obs_preview_points: int = 20

    # Past this, each group is cut to `obs_preview_points`.
    obs_inline_max: int = 2000

    # Display cap; SDMX row and byte caps separately bound the fetch.
    role_bulk_series_max: int = 20

    # A role-bearing bulk read up to this many rows is ranked whole; above it a fixed selection is
    # read. At about 300 bytes a row the default reads about 3 MB.
    role_bulk_rank_max_rows: int = 10_000

    @model_validator(mode="after")
    def _validate_bounds(self) -> ObservationSettings:
        if self.obs_preview_max_pairs < 1:
            raise ValueError(
                f"SEARCH_OBS_PREVIEW_MAX_PAIRS must be >= 1; got {self.obs_preview_max_pairs!r}"
            )
        if self.obs_preview_points < 1:
            raise ValueError(
                f"SEARCH_OBS_PREVIEW_POINTS must be >= 1; got {self.obs_preview_points!r}"
            )
        if self.obs_inline_max < 1:
            raise ValueError(f"SEARCH_OBS_INLINE_MAX must be >= 1; got {self.obs_inline_max!r}")
        if self.role_bulk_series_max < 1:
            raise ValueError(
                f"SEARCH_ROLE_BULK_SERIES_MAX must be >= 1; got {self.role_bulk_series_max!r}"
            )
        if self.role_bulk_rank_max_rows < 0:
            raise ValueError(
                f"SEARCH_ROLE_BULK_RANK_MAX_ROWS must be >= 0; got {self.role_bulk_rank_max_rows!r}"
            )
        return self


# Built on first read, after `runtime.config` has loaded `.env`.
SETTINGS: ObservationSettings | None = None


def observation_settings() -> ObservationSettings:
    global SETTINGS
    if SETTINGS is None:
        SETTINGS = ObservationSettings()
    return SETTINGS
