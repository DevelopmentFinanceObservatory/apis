"""Admission of new pinned copies against the daily pin budgets.

Every new pinned copy a caller asks for spends here, over a claim (`allowance.CopyClaim`, whose
module has the state table): `copy_to_pinned` for the pin door's named artefact and each frame
and derived root a share's create or snapshot conversion pins
(`dfo_apis.presentation.frames.frame_store.LiveFrameStore.pin`), each under a separate claim. A keep of a v2 version spends the same units with no claim,
in the transaction that writes its `hold` row, which records them as its charge
(`spend_keep_units`). The serving-frame copies a
pin makes (`doors.pin`) and the canonical frames `maintenance` renders again copy without it and spend
nothing. A copy spends one unit of the day's pin budget (`AllowanceKind.pin_budget`,
`DATASETS_PIN_DAILY_MAX`) and, for an open caller, one unit of the open callers' budget
(`AllowanceKind.open_pin_budget`, `DATASETS_PIN_OPEN_DAILY_MAX`) and one of the caller's `pin`
limit (`DATASETS_PIN_DAILY_ALLOWANCE`), all together onto its claim before the copy, so a
refusal by one spends none of the others. A spent budget refuses `PinBudgetExhausted` or
`OpenPinBudgetExhausted`, 503 with `retryable: true` and `Retry-After` naming the reset at the
next UTC midnight, and a spent limit `AllowanceExhausted`, 429. A unit reserved by a `held`
claim or a `copying` claim with an unknown outcome can come back, so its limit refuses `PinUnitHeld`, 503
with `retryable: true` and a `Retry-After` of `allowance.RUNNING_CLAIM_RETRY_SECONDS` while the
claim's lease runs, else `allowance.SWEEP_INTERVAL_SECONDS`.

The units pay for the copy that stands, and one mechanism settles every copy. The claim is
`copying` before the copy, and the copy's result settles it: a new object is `landed`, and a
deduplicated copy, made by a concurrent pin whose units pay for it, or working bytes gone refund.
A copy that fails otherwise reads the pinned object with the short read a work permit allows:
absent refunds, present keeps the units, and a read that fails leaves the claim `copying` for
`sweep_copy_claims` to settle with the long read. A copy that stands keeps its units through any
later failure of the write that asked for it, since the pinned bytes stay. A caller that skips
the copy for an artefact already pinned spends nothing.

A pin knows its digest and source before it spends, so `copy_to_pinned` spends and writes its
claim already `copying` in one transaction (`begin_pin_copy`) and deletes it as it settles, also
one, refunding unless the copy landed. A new copy takes two ledger transactions, and a refusal
one. Its random key is never retried, so a pin's claim keeps nothing once it settles.

`begin_pin_copy` writes the copy lease, the store's `copy_lands_within` plus one round trip under
the store's configured bounds, from the time it reads in its transaction. The copy starts only
while the whole of `copy_lands_within` is left on that lease once the write has returned, so the
transaction's time sits outside the copy's budget, and refuses `CopyClaimUnsettled` otherwise. A
stale unit answers `PinUnitHeld` until `sweep_copy_claims`, the five-minute backstop, settles it.

Counted from the spend, a crash can delay returning a pin's unit for at most the copy lease plus
the sweep interval. Under the default values (`CopyBounds()` and the five-minute schedule) that is
100 + 300 = 400 seconds. A refund lands on the UTC day that spent the unit, so after midnight it
changes nothing a caller can see, since that day's limits stop applying.

Three causes can land a copy after its units came back, each at most one free object per digest:
a copy whose reply trickles past its lease, a client-side `copy_blob` timeout with the server still
copying, and a lost response retried with `if_generation_match=0`, which reads as deduplicated. A
pin landing first leaves two sets spent, since an existence read cannot say who paid.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import cast
from uuid import uuid4

from dfo_apis.datasets.admission.allowance import (
    BUDGET_KEY,
    SWEEP_INTERVAL_SECONDS,
    AllowanceExhausted,
    AllowanceKind,
    ClaimState,
    CopyClaim,
    SharedAllowanceLedger,
    Spend,
    seconds_to_reset,
    utc_day,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.artifacts.errors import (
    ArtifactNotFoundError,
)
from dfo_apis.stores.artifacts.store import (
    ArtifactStore,
    ExistsRead,
    StoredArtifact,
    Tier,
)
from dfo_apis.stores.database.bounds import TransactionBounds
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import HoldCharge
from dfo_data_tools.platform.wire.caller import Caller
from dfo_data_tools.platform.wire.problem import Refusal


def sweep_budget(bounds: TransactionBounds) -> timedelta:
    """How long into a run a sweep may still start a claim: the five-minute interval less one
    ledger write's stall bound under the store's configured `bounds`, which every claim reserves.
    A `copying` claim also reserves its long read (`ExistsRead.long.within`). One
    `sweep-export-claims` run then ends before the next starts. The daily `sweep` task settles
    claims the same way and then lists both buckets, so it can still run beside a five-minute
    run, and the generation fences make the second writer to a claim change nothing."""
    return timedelta(seconds=SWEEP_INTERVAL_SECONDS) - bounds.stall


_UNSETTLED_RETRY_SECONDS = 30
"""`CopyClaimUnsettled`'s wait: the pinned bucket could not be read, and a quick retry would
only take a work permit to fail again."""


__all__ = [
    "CopyClaimUnsettled",
    "OpenPinBudgetExhausted",
    "PinBudgetExhausted",
    "PinUnitHeld",
    "copy_to_pinned",
    "spend_keep_units",
    "sweep_budget",
    "sweep_copy_claims",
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
    """A claim, of a running copy or a dead one, has the last unit of a pin limit, and may give
    it back. Maps to retryable `service_unavailable`, 503, with `Retry-After` of
    `retry_after`."""

    code = "service_unavailable"
    retryable = True
    detail = "the last unit of a pin limit is held by a copy that has not settled; retry"

    def __init__(self, *, retry_after: int) -> None:
        self.headers = MappingProxyType({"Retry-After": str(retry_after)})
        super().__init__()


class CopyClaimUnsettled(Refusal):
    """A copy cannot go on over its claim: another writer moved it, its lease passed, or the
    pinned object that settles an earlier copy could not be read. Maps to retryable
    `service_unavailable`, 503, with `Retry-After` of `_UNSETTLED_RETRY_SECONDS`."""

    code = "service_unavailable"
    retryable = True
    detail = "the claim this copy runs under is not settled; retry"
    headers = MappingProxyType({"Retry-After": str(_UNSETTLED_RETRY_SECONDS)})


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
    """The refusal of the spend `exhausted` stopped: `PinUnitHeld` when a claim has the
    unit, else the copy's for the day that spent it."""
    if exhausted.held_for is not None:
        return PinUnitHeld(retry_after=exhausted.held_for)
    budget = _BUDGET_REFUSALS.get(exhausted.kind)
    return exhausted if budget is None else budget(limit=exhausted.limit, now=exhausted.now)


def _landed(artifacts: ArtifactStore, digest: str) -> bool | None:
    """Whether the pinned object of `digest` exists, `None` when the read fails. The read is
    `ExistsRead.short`, since its caller has a ledger reservation."""
    try:
        return artifacts.exists(digest, tier=Tier.pinned)
    except Exception:
        logger.exception("Reading the pinned object %s failed", digest)
        return None


def _copy_lease(artifacts: ArtifactStore, allowances: SharedAllowanceLedger) -> timedelta:
    """The lease a begun copy runs under: its landing time, and one round trip under the
    ledger's configured bounds for the write that reads the clock for it. A write that takes
    longer leaves less than the landing time, and `_settled_copy` copies nothing."""
    return artifacts.copy_lands_within + allowances.bounds.round_trip


def _settle_by_pinned(
    artifacts: ArtifactStore, digest: str, settle: Callable[[bool], None]
) -> None:
    """Settle a `copying` claim through `settle(landed)` by whether the pinned object of
    `digest` stands, or leave it to the sweep when that read fails."""
    landed = _landed(artifacts, digest)
    if landed is not None:
        settle(landed)


def _settled_copy(
    artifacts: ArtifactStore,
    digest: str,
    *,
    source: tuple[str, str],
    expires_at: datetime,
    clock: Clock,
    settle: Callable[[bool], None],
) -> StoredArtifact:
    """Copy `digest` from `source`, a bucket and object name, to the pinned tier under a
    `copying` claim whose lease ends at `expires_at`, and settle the claim through
    `settle(landed)` by what the copy shows: a new object landed, and a deduplicated copy or
    working bytes gone did not. Any other failure reads the pinned object and leaves the claim
    to the sweep when that read fails too.

    Raises:
        CopyClaimUnsettled: Too little of the lease was left to copy. Nothing is copied.
        ArtifactNotFoundError: The working bytes are gone.
        ArtifactWriteError, ArtifactInventoryError: The copy failed.
    """
    # Measured once the write that began the copy has returned, so the copy starts only with
    # its whole landing time left.
    if clock() + artifacts.copy_lands_within > expires_at:
        settle(False)
        raise CopyClaimUnsettled()
    try:
        copied = artifacts.copy(digest, from_tier=Tier.working, to_tier=Tier.pinned, source=source)
    except ArtifactNotFoundError:
        settle(False)
        raise
    except Exception:
        _settle_by_pinned(artifacts, digest, settle)
        raise
    settle(not copied.deduplicated)
    return copied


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
    pinned tier, spending the units one new pinned copy takes onto a separate claim (see the
    module docstring), and return the pinned copy. `caller` names an open caller, and `None` a
    caller with the pin grant or a service write, which spends the pin budget alone.
    `allowances=None` copies without spending, for an operator's run.

    The spend writes the claim already `copying`, and the settle deletes it, so a new copy takes
    two ledger transactions and a refusal one.

    Raises:
        PinBudgetExhausted: The day's pin budget is spent. Nothing is copied.
        OpenPinBudgetExhausted: The open callers' budget is spent. Nothing is copied.
        AllowanceExhausted: The caller's `pin` limit is spent. Nothing is copied.
        PinUnitHeld: A claim has the last unit. Nothing is copied.
        CopyClaimUnsettled: Too little lease was left to copy. Nothing is copied.
        DatasetsStoreUnavailable: The units could not be spent. Nothing is copied.
        ArtifactNotFoundError: The working bytes are gone. The units are given back.
        ArtifactWriteError, ArtifactInventoryError: The copy failed. The units are given back
            when the pinned object is absent, and the sweep settles a read that failed.
    """
    if allowances is None:
        return artifacts.copy(
            artifact_digest, from_tier=Tier.working, to_tier=Tier.pinned, source=source
        )
    try:
        claim = allowances.begin_pin_copy(
            f"pin_{uuid4().hex}",
            _pin_spends(caller),
            artifact_digest,
            clock=clock,
            lease=_copy_lease(artifacts, allowances),
        )
    except AllowanceExhausted as exhausted:
        raise _spend_refusal(exhausted) from None
    return _settled_copy(
        artifacts,
        artifact_digest,
        source=source,
        expires_at=claim.expires_at,
        clock=clock,
        settle=lambda landed: _close_pin_claim(allowances, claim, landed=landed),
    )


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
    row. The units are spent together with no claim and commit with the `hold` row, so one keep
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


def _close_pin_claim(allowances: SharedAllowanceLedger, claim: CopyClaim, *, landed: bool) -> None:
    """Delete a pin's claim, refunding its units unless `landed`. Its random key is never
    retried, so a landed claim has nothing left to keep. The copy's outcome stands, so a write
    that fails is not raised: a refund whose connection broke is tried once more, on a fresh
    connection, since the pool discards a broken one, and a claim left behind goes to the sweep.
    After a deduplicated copy the sweep finds the pinned object and keeps the units, the rare
    case where a pin is charged for a copy it did not make, so that failure logs at ERROR with
    the claim's key."""
    try:
        allowances.close_claim(claim, landed=landed)
        return
    except DatasetsStoreUnavailable as exc:
        if landed or not exc.connection_broken:
            _left_to_sweep(claim)
            return
    except Exception:
        _left_to_sweep(claim)
        return
    try:
        allowances.close_claim(claim, landed=landed)
    except Exception:
        _left_to_sweep(claim)


def _left_to_sweep(claim: CopyClaim) -> None:
    logger.exception(
        "Closing the pin claim %s failed; the sweep settles it, keeping its units if the "
        "pinned object stands",
        claim.key,
    )


def _settle_stale_claim(
    claim: CopyClaim,
    *,
    allowances: SharedAllowanceLedger,
    artifacts: ArtifactStore,
    now: datetime,
) -> bool:
    """Move one stale claim on, and return whether it moved. A `copying` claim is judged by the
    pinned object, and a `landed` one stays through its UTC day so that a retry finds its paid
    copy: from the next day a retry accounts for separate units, which the pinned bytes give back."""
    if claim.state == ClaimState.copying and artifacts.exists(
        cast(str, claim.digest), tier=Tier.pinned, read=ExistsRead.long
    ):
        return allowances.settle_copy(claim, landed=True, expires_at=claim.expires_at) is not None
    if claim.state == ClaimState.landed and utc_day(cast(datetime, claim.spent_at)) >= utc_day(now):
        return False
    return allowances.close_claim(claim)


def sweep_copy_claims(
    *,
    allowances: SharedAllowanceLedger,
    artifacts: ArtifactStore,
    now: datetime,
    monotonic: Callable[[], float] = time.monotonic,
) -> tuple[int, int, int]:
    """Settle every claim whose lease has passed at `now`, one by one, `held` ones first, and
    return how many moved, how many failed and how many were left for the next run. A claim
    starts only before `sweep_budget` has run out, which reserves its ledger write, and a
    `copying` claim only while its whole `ExistsRead.long` fits before then too. Each names its
    generation, so a second run or a writer that got there first leaves nothing to do."""
    settled = failed = 0
    stop = monotonic() + sweep_budget(allowances.bounds).total_seconds()
    read_within = ExistsRead.long.within.total_seconds()
    claims = allowances.expired_claims(now)
    for started, claim in enumerate(claims):
        reads = claim.state == ClaimState.copying
        if monotonic() + (read_within if reads else 0.0) > stop:
            return settled, failed, len(claims) - started
        try:
            settled += _settle_stale_claim(
                claim, allowances=allowances, artifacts=artifacts, now=now
            )
        except Exception:
            logger.exception("Settling the claim of %s failed", claim.key)
            failed += 1
    return settled, failed, 0
