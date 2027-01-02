"""Admission of new pinned copies against the daily pin budgets.

All of a copy's units are spent in one transaction before it, so a refusal by one spends none. The
units pay for the copy that stands and are given back when none does. A process that dies in the
copy leaves them spent until the next UTC midnight.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime
from types import MappingProxyType

from dfo_apis.datasets.admission.allowance import (
    BUDGET_KEY,
    AllowanceExhausted,
    AllowanceKind,
    SharedAllowanceLedger,
    Spend,
    seconds_to_reset,
)
from dfo_apis.stores.artifacts.errors import (
    ArtifactNotFoundError,
)
from dfo_apis.stores.artifacts.store import (
    ArtifactStore,
    StoredArtifact,
    Tier,
)
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import HoldCharge
from dfo_data_tools.platform.wire.caller import Caller
from dfo_data_tools.platform.wire.problem import Refusal

__all__ = [
    "OpenPinBudgetExhausted",
    "PinBudgetExhausted",
    "PinUnitHeld",
    "copy_to_pinned",
    "spend_keep_units",
]

logger = logging.getLogger(__name__)


class PinBudgetExhausted(Refusal):
    """The day's `DATASETS_PIN_DAILY_MAX` new pinned copies are made. Maps to 503 with
    `retryable: true`, since the budget resets and a pin that raced to an existing copy gives its
    unit back, and `Retry-After` naming the reset at the next UTC midnight."""

    code = "service_unavailable"
    retryable = True
    detail = "today's budget of new pinned copies is spent; it resets at the next UTC midnight"

    def __init__(self, *, limit: int, now: datetime) -> None:
        self.limit = limit
        self.headers = MappingProxyType({"Retry-After": str(seconds_to_reset(now))})
        super().__init__(f"today's budget of {limit} new pinned copies is spent")


class OpenPinBudgetExhausted(Refusal):
    """The day's `DATASETS_PIN_OPEN_DAILY_MAX` new pinned copies for callers without the pin
    grant are made. Maps to 503 with `retryable: true` and `Retry-After` naming the reset, as
    `PinBudgetExhausted` does."""

    code = "service_unavailable"
    retryable = True
    detail = (
        "today's budget of new pinned copies for open callers is spent; it resets at the next "
        "UTC midnight"
    )

    def __init__(self, *, limit: int, now: datetime) -> None:
        self.limit = limit
        self.headers = MappingProxyType({"Retry-After": str(seconds_to_reset(now))})
        super().__init__(
            f"today's budget of {limit} new pinned copies for callers without the pin grant "
            "is spent"
        )


class PinUnitHeld(Refusal):
    """A keep that has not finished has the last unit of a pin limit, and may give it back. Maps to retryable `service_unavailable`, 503, with `Retry-After` of
    `retry_after`."""

    code = "service_unavailable"
    retryable = True
    detail = "the last unit of a pin limit is held by a copy that has not settled; retry"

    def __init__(self, *, retry_after: int) -> None:
        self.headers = MappingProxyType({"Retry-After": str(retry_after)})
        super().__init__()


_BUDGET_REFUSALS = {
    AllowanceKind.pin_budget: PinBudgetExhausted,
    AllowanceKind.open_pin_budget: OpenPinBudgetExhausted,
}


def _pin_spends(caller: Caller | None) -> list[Spend]:
    spends = [Spend(BUDGET_KEY, AllowanceKind.pin_budget)]
    if caller is not None:
        spends += [
            Spend(BUDGET_KEY, AllowanceKind.open_pin_budget),
            Spend(caller.key, AllowanceKind.pin),
        ]
    return spends


def _spend_refusal(exhausted: AllowanceExhausted) -> Refusal:
    if exhausted.held_for is not None:
        return PinUnitHeld(retry_after=exhausted.held_for)
    budget = _BUDGET_REFUSALS.get(exhausted.kind)
    return exhausted if budget is None else budget(limit=exhausted.limit, now=exhausted.now)


def _absent(artifacts: ArtifactStore, digest: str) -> bool:
    try:
        return not artifacts.exists(digest, tier=Tier.pinned)
    except Exception:
        logger.exception("Reading the pinned object %s failed", digest)
        return False


def _give_back(
    allowances: SharedAllowanceLedger, spends: Sequence[Spend], *, spent_at: datetime
) -> None:
    """A failed refund is logged, not raised or retried: one whose connection broke can have
    committed, and a second would give back a unit another copy spent.
    """
    try:
        allowances.refund_units(spends, spent_at=spent_at)
    except Exception:
        logger.exception(
            "Refunding %s failed; the units stay spent until the next UTC midnight",
            [spend.kind.value for spend in spends],
        )


def copy_to_pinned(
    artifacts: ArtifactStore,
    artifact_digest: str,
    *,
    source: tuple[str, str],
    allowances: SharedAllowanceLedger | None,
    caller: Caller | None,
    clock: Clock,
) -> StoredArtifact:
    """Copy `artifact_digest` from its working copy at `source` to the pinned tier, spending its
    units. A failed copy keeps its units unless the pinned object is read as absent.

    Raises:
        PinBudgetExhausted, OpenPinBudgetExhausted, AllowanceExhausted, PinUnitHeld: Nothing copied.
        DatasetsStoreUnavailable: The units could not be spent. Nothing is copied.
        ArtifactNotFoundError: The working bytes are gone.
        ArtifactWriteError, ArtifactInventoryError: The copy failed.
    """

    def copy() -> StoredArtifact:
        return artifacts.copy(
            artifact_digest, from_tier=Tier.working, to_tier=Tier.pinned, source=source
        )

    if allowances is None:
        return copy()
    spends = _pin_spends(caller)
    try:
        spent_at = allowances.spend_units(spends, clock=clock)
    except AllowanceExhausted as exhausted:
        raise _spend_refusal(exhausted) from None
    try:
        copied = copy()
    except Exception as exc:
        if isinstance(exc, ArtifactNotFoundError) or _absent(artifacts, artifact_digest):
            _give_back(allowances, spends, spent_at=spent_at)
        raise
    if copied.deduplicated:
        _give_back(allowances, spends, spent_at=spent_at)
    return copied


def spend_keep_units(
    allowances: SharedAllowanceLedger | None,
    tx: Transaction,
    *,
    caller: Caller | None,
    clock: Clock,
) -> HoldCharge | None:
    """Spend a pinned copy's units inside `tx`, the keep's transaction that writes its `hold` row.

    The units commit with the row, which records them as its charge, and ending the row on an unkept
    version refunds them. Refusals raised out of `tx` roll the spends back.
    """
    if allowances is None:
        return None
    spends = _pin_spends(caller)
    try:
        spent_at = allowances.spend_units_in(tx, spends, clock=clock)
    except AllowanceExhausted as exhausted:
        raise _spend_refusal(exhausted) from None
    return HoldCharge(units={spend.kind.value: spend.key for spend in spends}, charged_at=spent_at)
