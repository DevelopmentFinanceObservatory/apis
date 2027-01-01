"""Subscriptions for live components, including viewers with no `hold` rows."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import cast

from dfo_apis.stores.database.store import Transaction


@dataclass(frozen=True, slots=True)
class Subscriber:
    component_id: str
    pass_id: int


def present(tx: Transaction) -> bool:
    """Whether the additive subscription schema has been applied."""
    return (
        tx.fetch_one(
            "SELECT 1 WHERE to_regclass('datasets.component_live_subscription') IS NOT NULL"
        )
        is not None
    )


def datasets(tx: Transaction) -> list[str]:
    if not present(tx):
        return []
    return [
        cast(str, row["dataset_id"])
        for row in tx.fetch_all(
            "SELECT DISTINCT dataset_id FROM datasets.component_live_subscription ORDER BY dataset_id"
        )
    ]


def subscribed(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, int]:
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
    """Call under the component's lock. Returns its pass cursor."""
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
    if present(tx):
        tx.execute(
            "DELETE FROM datasets.component_live_subscription WHERE component_id = %s",
            (component_id,),
        )


def batch(
    tx: Transaction, *, dataset_id: str, target: str, after: int, limit: int
) -> list[Subscriber]:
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
