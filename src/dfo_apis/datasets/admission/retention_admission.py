"""Admission of new pinned copies against the daily pin budgets.

Every new pinned copy a caller asks for spends here: `copy_to_pinned` for the pin door's named
artefact and each frame and derived root a share's create or snapshot conversion pins
(`dfo_apis.presentation.frames.frame_store.LiveFrameStore.pin`). A keep of a v2 version spends the
same units in the transaction that writes its `hold` row, which records them as its charge
(`spend_keep_units`). The serving-frame copies a pin makes (`doors.pin`) and the canonical frames
`maintenance` renders again copy without it and spend nothing. A copy spends one unit of the day's
pin budget (`AllowanceKind.pin_budget`, `DATASETS_PIN_DAILY_MAX`) and, for an open caller, one unit
of the open callers' budget (`AllowanceKind.open_pin_budget`, `DATASETS_PIN_OPEN_DAILY_MAX`) and one
of the caller's `pin` limit (`DATASETS_PIN_DAILY_ALLOWANCE`), all in one transaction before the
copy, so a refusal by one spends none of the others. A spent budget refuses `PinBudgetExhausted` or
`OpenPinBudgetExhausted`, 503 with `retryable: true` and `Retry-After` naming the reset at the
next UTC midnight, and a spent limit `AllowanceExhausted`, 429. A unit charged to a keep that has
not finished can come back, so its limit refuses `PinUnitHeld`, 503 with `retryable: true` and a
`Retry-After` of `allowance.UNFINISHED_KEEP_RETRY_SECONDS`.

The units pay for the copy that stands. A deduplicated copy, made by a concurrent pin whose units
pay for it, gives them back, and so does one whose working bytes are gone. A copy that fails
otherwise reads the pinned object: absent gives them back, and present or unreadable keeps them. A
copy that stands keeps its units through any later failure of the write that asked for it, since
the pinned bytes stay. A caller that skips the copy for an artefact already pinned spends nothing.

A process that dies during the copy, or a refund that cannot be written, leaves the units spent
until the day's limits reset at the next UTC midnight, one copy's units at most.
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
    """The units one new pinned copy takes for `caller`, in the order they refuse."""
    spends = [Spend(BUDGET_KEY, AllowanceKind.pin_budget)]
    if caller is not None:
        spends += [
            Spend(BUDGET_KEY, AllowanceKind.open_pin_budget),
            Spend(caller.key, AllowanceKind.pin),
        ]
    return spends


def _spend_refusal(exhausted: AllowanceExhausted) -> Refusal:
    """The refusal of the spend `exhausted` stopped: `PinUnitHeld` when an unfinished
    keep has the unit, else the copy's for the day that spent it."""
    if exhausted.held_for is not None:
        return PinUnitHeld(retry_after=exhausted.held_for)
    budget = _BUDGET_REFUSALS.get(exhausted.kind)
    return exhausted if budget is None else budget(limit=exhausted.limit, now=exhausted.now)


def _absent(artifacts: ArtifactStore, digest: str) -> bool:
    """Whether the pinned object of `digest` was read and does not exist."""
    try:
        return not artifacts.exists(digest, tier=Tier.pinned)
    except Exception:
        logger.exception("Reading the pinned object %s failed", digest)
        return False


def _give_back(
    allowances: SharedAllowanceLedger, spends: Sequence[Spend], *, spent_at: datetime
) -> None:
    """Refund `spends`. The copy's outcome stands, so a refund that fails is logged and not raised.
    It is not tried again: one whose connection broke can have been committed, and a second would
    give back a unit that another copy spent."""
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
    """Copy `artifact_digest` from its working copy at `source`, a bucket and object name, to the
    pinned tier, spending the units one new pinned copy takes (see the module docstring), and
    return the pinned copy. `caller` names an open caller, and `None` a caller with the pin grant
    or a service write, which spends the pin budget alone. `allowances=None` copies without
    spending, for an operator's run.

    Raises:
        PinBudgetExhausted: The day's pin budget is spent. Nothing is copied.
        OpenPinBudgetExhausted: The open callers' budget is spent. Nothing is copied.
        AllowanceExhausted: The caller's `pin` limit is spent. Nothing is copied.
        PinUnitHeld: An unfinished keep has the last unit. Nothing is copied.
        DatasetsStoreUnavailable: The units could not be spent. Nothing is copied.
        ArtifactNotFoundError: The working bytes are gone. The units are given back.
        ArtifactWriteError, ArtifactInventoryError: The copy failed. The units are given back
            when the pinned object is absent.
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
    """Spend the units one new pinned copy takes for `caller`, as `copy_to_pinned` spends them,
    in `tx`, the transaction of a keep of a v2 version that writes its holder's `hold` row on an
    unkept version (`keeping.keep`), and return them as the charge the keep records on that
    row. The units commit with the `hold` row, so one keep
    per holder and version pays. The transaction that ends the row on a version still unkept
    refunds the charge (`v2_versions.release_unkept_holds`, `v2_versions.release_hold`).
    `allowances=None` spends nothing and returns `None`, for an operator's run.

    Raises:
        PinBudgetExhausted, OpenPinBudgetExhausted, AllowanceExhausted, PinUnitHeld: As
            `copy_to_pinned`. Raised out of `tx`, they roll its spends back.
    """
    if allowances is None:
        return None
    spends = _pin_spends(caller)
    try:
        spent_at = allowances.spend_units_in(tx, spends, clock=clock)
    except AllowanceExhausted as exhausted:
        raise _spend_refusal(exhausted) from None
    return HoldCharge(units={spend.kind.value: spend.key for spend in spends}, charged_at=spent_at)
