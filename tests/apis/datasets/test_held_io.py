"""A held ledger reservation prevents transactions only in the context that holds it."""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Callable

import pytest

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.execution.deps import build_ledger
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from tests.apis.datasets._held_io import HeldTransactionRefused
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore


async def _on_the_loop(open_: Callable[[], None]) -> None:
    open_()


@pytest.mark.parametrize(
    ("opened_in", "refused"),
    [
        pytest.param(lambda open_: open_(), True, id="holding-context"),
        pytest.param(lambda open_: contextvars.Context().run(open_), False, id="another-request"),
        pytest.param(
            lambda open_: contextvars.Context().run(asyncio.run, _on_the_loop(open_)),
            False,
            id="another-loop",
        ),
    ],
)
def test_no_transaction_runs_while_a_reservation_is_held(
    refused_held_transactions: list[str],
    opened_in: Callable[[Callable[[], None]], None],
    refused: bool,
) -> None:
    """The holding context is refused until its slot ends; any other context is not."""
    settings = DatasetsBuildSettings.from_env()
    ledger = build_ledger(settings)
    store = FakeVersionRecordDatasetStore()

    def open_transaction() -> None:
        with store.transaction():
            pass

    try:
        with bounded_materialise_slot(
            ledger, charge=pricing.build(settings.materialise_build_charge_bytes), wait_seconds=0
        ):
            if refused:
                with pytest.raises(HeldTransactionRefused):
                    opened_in(open_transaction)
            else:
                opened_in(open_transaction)
        opened_in(open_transaction)
    finally:
        store.close()
    assert len(refused_held_transactions) == int(refused)
    refused_held_transactions.clear()
