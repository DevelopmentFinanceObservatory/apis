"""Connect to the `presentation` database with the IAM runtime role or password migrator
role, using Cloud SQL Connector or TCP. Settings reuse `dfo_apis.stores.database.connection` under the
`PRESENTATION_STORE_` prefix. Transport failures retain `DatasetStoreConnectionError`.
"""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from dfo_apis.presentation.store.errors import PresentationStoreConfigError
from dfo_apis.stores.database.connection import BaseConnectionSettings

__all__ = ["PresentationStoreSettings"]


class PresentationStoreSettings(BaseConnectionSettings):
    """`BaseConnectionSettings` under the `PRESENTATION_STORE_` prefix.
    Mirrors `dfo_apis.stores.database.connection.ConnectionSettings` field-for-field,
    with its own `database` default and a smaller `pool_size` default.
    """

    model_config = SettingsConfigDict(env_prefix="PRESENTATION_STORE_", frozen=True)

    config_error: ClassVar[type[Exception]] = PresentationStoreConfigError
    store_name: ClassVar[str] = "the presentation store"

    database: str = "presentation"
    pool_size: int = Field(default=2, ge=1)
