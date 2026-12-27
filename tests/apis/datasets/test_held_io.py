"""Held bytes prevent transactions only in the context that holds them."""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Callable

import pytest

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.admission.ledger import HandedBytes, hand_over_held
from dfo_apis.datasets.execution.deps import build_ledger
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from tests.apis.datasets._held_io import HeldTransactionRefused
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore


async def _on_the_loop(open_: Callable[[], None]) -> None:
    open_()


def assert_held_transaction_guard(
    refused_held_transactions: list[str],
    opened_in: Callable[[Callable[[], None], HandedBytes], None],
    refused: bool,
) -> None:
    """Check the held transaction guard and clear the deliberately refused reads."""
    settings = DatasetsBuildSettings.from_env()
    ledger = build_ledger(settings)
    store = FakeVersionRecordDatasetStore()

    class Body:
        pass

    body = Body()
    try:
        with bounded_materialise_slot(
            ledger, charge=pricing.build(settings.materialise_build_charge_bytes), wait_seconds=0
        ):
            handed = hand_over_held(body, keep=1)

        def open_transaction() -> None:
            with store.transaction():
                pass

        if refused:
            with pytest.raises(HeldTransactionRefused):
                opened_in(open_transaction, handed)
        else:
            opened_in(open_transaction, handed)
        handed()
        opened_in(open_transaction, handed)
    finally:
        store.close()
    assert len(refused_held_transactions) == int(refused)
    refused_held_transactions.clear()


@pytest.mark.parametrize(
    ("opened_in", "refused"),
    [
        pytest.param(lambda open_, _handed: open_(), True, id="handing-context"),
        pytest.param(
            lambda open_, _handed: contextvars.Context().run(open_), False, id="another-request"
        ),
        pytest.param(
            lambda open_, _handed: contextvars.Context().run(asyncio.run, _on_the_loop(open_)),
            False,
            id="another-loop",
        ),
    ],
)
def test_no_transaction_runs_while_handed_bytes_are_held(
    refused_held_transactions: list[str],
    opened_in: Callable[[Callable[[], None], HandedBytes], None],
    refused: bool,
) -> None:
    assert_held_transaction_guard(refused_held_transactions, opened_in, refused)
