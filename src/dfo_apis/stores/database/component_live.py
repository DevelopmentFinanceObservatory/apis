"""Dataset-side subscriptions for live components, including viewers without `hold` rows."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import cast

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.stores.database.store import Transaction
from dfo_data_tools.platform.runtime.flags import lenient_bool


@dataclass(frozen=True, slots=True)
class Subscriber:
    """A component to visit in a pass, ordered by its durable numeric cursor."""

    component_id: str
    pass_id: int


class ComponentWriteSettings(BaseSettings):
    """`DFO_V2_COMPONENT_WRITES`, read on each construction. Only `1` and `true` turn it on,
    ignoring case and surrounding whitespace. The app mounts the `/v2` component write routes
    with it, beside `DFO_V2_MOUNT_COMPONENTS`, and the stores schedule component passes with
    it."""

    model_config = SettingsConfigDict(env_prefix="DFO_")

    v2_component_writes: bool = False

    @field_validator("v2_component_writes", mode="before")
    @classmethod
    def _parse_flag(cls, value: object) -> object:
        return lenient_bool(truthy=frozenset({"1", "true"}), strip=True)(value)


def scheduling_enabled() -> bool:
    """Whether new component passes are scheduled: `DFO_V2_COMPONENT_WRITES` is on."""
    return ComponentWriteSettings().v2_component_writes


def present(tx: Transaction) -> bool:
    """Whether the additive subscription schema has been applied."""
    return (
        tx.fetch_one(
            "SELECT 1 WHERE to_regclass('datasets.component_live_subscription') IS NOT NULL"
        )
        is not None
    )


def datasets(tx: Transaction) -> list[str]:
    """Datasets requiring independent live refresh, including those without `hold` rows."""
    if not present(tx):
        return []
    return [
        cast(str, row["dataset_id"])
        for row in tx.fetch_all(
            "SELECT DISTINCT dataset_id FROM datasets.component_live_subscription ORDER BY dataset_id"
        )
    ]


def subscribed(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, int]:
    """How many live components are drawn on each of `dataset_ids` that has any."""
    if not present(tx):
        return {}
    return {
        cast(str, row["dataset_id"]): cast(int, row["components"])
        for row in tx.fetch_all(
            "SELECT dataset_id, count(*) AS components FROM datasets.component_live_subscription "
            "WHERE dataset_id = ANY(%s) GROUP BY dataset_id",
            (sorted(dataset_ids),),
        )
    }


def has_subscribers(tx: Transaction, dataset_id: str) -> bool:
    """Whether publication should enqueue a component pass for this dataset."""
    return (
        present(tx)
        and tx.fetch_one(
            "SELECT 1 FROM datasets.component_live_subscription WHERE dataset_id = %s LIMIT 1",
            (dataset_id,),
        )
        is not None
    )


def update(
    tx: Transaction,
    *,
    component_id: str,
    dataset_id: str,
    drawn_on: str | None,
    checked_on: str | None,
) -> int:
    """Set the subscription under its component lock and return its pass cursor."""
    row = tx.fetch_one(
        """
        INSERT INTO datasets.component_live_subscription (component_id, dataset_id, drawn_on, checked_on)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (component_id) DO UPDATE SET dataset_id = EXCLUDED.dataset_id,
            drawn_on = EXCLUDED.drawn_on, checked_on = EXCLUDED.checked_on
        RETURNING pass_id
        """,
        (component_id, dataset_id, drawn_on, checked_on),
    )
    assert row is not None
    return cast(int, row["pass_id"])


def remove(tx: Transaction, component_id: str) -> None:
    """Remove a fixed or withdrawn component from live discovery."""
    if present(tx):
        tx.execute(
            "DELETE FROM datasets.component_live_subscription WHERE component_id = %s",
            (component_id,),
        )


def batch(
    tx: Transaction, *, dataset_id: str, target: str, after: int, limit: int
) -> list[Subscriber]:
    """Live components not already drawn or checked against this head."""
    rows = tx.fetch_all(
        """
        SELECT component_id, pass_id FROM datasets.component_live_subscription
        WHERE dataset_id = %s AND pass_id > %s
          AND drawn_on IS DISTINCT FROM %s AND checked_on IS DISTINCT FROM %s
        ORDER BY pass_id LIMIT %s
        """,
        (dataset_id, after, target, target, limit),
    )
    return [Subscriber(cast(str, row["component_id"]), cast(int, row["pass_id"])) for row in rows]
