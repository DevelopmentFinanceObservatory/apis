from __future__ import annotations

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ObservationSettings(BaseSettings):
    """Observation preview caps, read from `SEARCH_*` environment variables.

    Field names are the `SEARCH_` env var name lowercased with that prefix stripped.
    """

    model_config = SettingsConfigDict(env_prefix="SEARCH_", extra="forbid")

    # Caps (stat_var, role_tuple) preview pairs.
    # Overflow omits the whole preview as observations_preview_too_large.
    # Partial subsets would misstate which members have data.
    obs_preview_max_pairs: int = 120

    # Latest points kept per observation group once `obs_inline_max` is exceeded.
    obs_preview_points: int = 20

    # Maximum points shown in full before each group is cut to `obs_preview_points`.
    obs_inline_max: int = 2000

    # Display cap on role-bearing groups (`StatVar`, role tuple). SDMX row and byte caps
    # separately bound the fetch.
    role_bulk_series_max: int = 20

    # Rows a role-bearing bulk read may return and still be read whole and ranked
    # (`role_bulk_order`). Above it the preview reads a fixed selection. About 300 bytes a
    # row on the wire, so the default reads about 3 MB.
    role_bulk_rank_max_rows: int = 10_000

    @model_validator(mode="after")
    def _validate_bounds(self) -> ObservationSettings:
        """Raises ValueError when the settings are built."""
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


# Built on first read, after `dfo_apis.search.runtime.config` has loaded `.env` into the environment. A
# test fixture installs a different instance with
# `monkeypatch.setattr(dfo_apis.search.runtime.observation_settings, "_SETTINGS", ObservationSettings(...))`.
_SETTINGS: ObservationSettings | None = None


def observation_settings() -> ObservationSettings:
    """Return the process-wide `ObservationSettings` object, building it on first use."""
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = ObservationSettings()
    return _SETTINGS
