"""The two settings that let Datasets serve v2 versions, read on each call.

`DFO_V2_KEEPING` (`keeping_enabled`) sends the frame pins of Presentation's shares through v2
keeping. `DFO_V2_MOUNT_DATASETS` mounts the v2 dataset routes. `v2_serving_enabled` is on when
either is, and lets a v1 reader be handed a v2 version. Both default off.
"""

from __future__ import annotations

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_data_tools.platform.runtime.flags import lenient_bool

__all__ = ["keeping_enabled", "v2_serving_enabled"]


class _KeepingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_")

    v2_keeping: bool = False

    @field_validator("v2_keeping", mode="before")
    @classmethod
    def _parse_flag(cls, value: object) -> object:
        return lenient_bool(truthy=frozenset({"1", "true"}), strip=True)(value)


def keeping_enabled() -> bool:
    """Whether `DFO_V2_KEEPING` is on, read on each call. Only `1` and `true` turn it on."""
    return _KeepingSettings().v2_keeping


class _MountSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_")

    v2_mount_datasets: bool = False

    @field_validator("v2_mount_datasets", mode="before")
    @classmethod
    def _parse_flag(cls, value: object) -> object:
        return lenient_bool(truthy=frozenset({"1", "true"}), strip=True)(value)


def v2_serving_enabled() -> bool:
    """Whether `DFO_V2_KEEPING` or `DFO_V2_MOUNT_DATASETS` is on, read on each call. Only `1`
    and `true` turn either on."""
    return keeping_enabled() or _MountSettings().v2_mount_datasets
