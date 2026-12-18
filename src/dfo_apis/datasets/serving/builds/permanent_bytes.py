"""Measure the pinned bytes cited versions use and report the advisory budget."""

from __future__ import annotations

import logging
from typing import cast

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.cloud_logging import log_event

logger = logging.getLogger(__name__)


class PermanentBytesSettings(BaseSettings):
    """The budget is an alarm threshold. It does not cap citations."""

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    permanent_bytes_budget: int = Field(default=500_000_000_000, ge=0)


def add(tx: Transaction, size: int) -> int:
    """Add the recorded bytes of versions made permanent in this transaction."""
    row = tx.fetch_one(
        "UPDATE datasets.permanent_bytes SET total = total + %s RETURNING total",
        (size,),
    )
    assert row is not None
    return cast(int, row["total"])


def reconcile(store: DatasetStore) -> int | None:
    """Count current files, excluding withdrawals whose objects are verified gone."""
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        # The maintenance image can run before the citation schema is applied.
        if (
            tx.fetch_one("SELECT 1 WHERE to_regclass('datasets.permanent_bytes') IS NOT NULL")
            is None
        ):
            return None
        # A concurrent citation adds its bytes after this count's snapshot.
        tx.execute("SELECT total FROM datasets.permanent_bytes FOR UPDATE")
        row = tx.fetch_one(
            """
            UPDATE datasets.permanent_bytes SET total = (
                SELECT COALESCE(sum((f.value ->> 'bytes')::bigint), 0)
                FROM datasets.v2_version AS v CROSS JOIN LATERAL jsonb_each(v.files) f
                WHERE v.cited_at IS NOT NULL AND NOT EXISTS (
                    SELECT 1 FROM datasets.withdrawal_purge AS p WHERE p.version_id = v.id
                )
            )
            RETURNING total
            """
        )
        assert row is not None
        total = cast(int, row["total"])
    report(total)
    return total


def report(total: int) -> None:
    """Log the total and produce the budget alert when it reaches the threshold."""
    budget = PermanentBytesSettings().permanent_bytes_budget
    log_event(logger, logging.INFO, "permanent_bytes", total=total, budget=budget)
    if total >= budget:
        log_event(
            logger,
            logging.WARNING,
            "permanent_bytes_over_budget",
            total=total,
            budget=budget,
        )
