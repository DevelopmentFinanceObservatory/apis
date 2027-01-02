"""Build identity for the `x-dfo-commit` header, from the image's `DFO_BUILD_COMMIT`."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class _BuildSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_")

    build_commit: str = ""


def build_commit() -> str:
    """`"unknown"` when unset or empty."""
    return _BuildSettings().build_commit or "unknown"
