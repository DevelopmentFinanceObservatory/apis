"""The mint door's exception classification, `classify_mint_exception`. It checks failures
that are not refusals (`dfo_apis.datasets.wire.refusals.failures`) first, then refusals (`dfo_apis.datasets.wire.refusals.classify`)."""

from __future__ import annotations

from dfo_apis.datasets.wire.refusals.backpressure import Backpressure
from dfo_apis.datasets.wire.refusals.classify import classify_datasets_refusal
from dfo_apis.datasets.wire.refusals.failures import classify_failure
from dfo_data_tools.platform.wire.problem import ProblemSpec


class MintBackpressure(Backpressure):
    """Mint or shared-materialisation capacity is full, including the definition door's
    shared gate."""

    code = "service_unavailable"

    detail = "the mint door is at its concurrent-materialisation capacity right now; retry"

    def __init__(self, *, ask_bytes: int | None = None, for_swap: bool = False) -> None:
        """`ask_bytes` is what the refused ledger reservation asked, `None` for a refusal of
        anything else. `for_swap` says a graph release swap refused it: one waited for the
        ledger or had it, or had replaced the bound release."""
        super().__init__()
        self.ask_bytes = ask_bytes
        self.for_swap = for_swap


class MintBackgroundDeclined(MintBackpressure):
    """A background mint (`dfo_apis.datasets.admission.background_admission`) met a limit a foreground mint
    would wait on or be refused by, or one it could take only by leaving no place for
    foreground callers, and was refused with nothing queued. It answers 503
    `service_unavailable` with `constraint_id` `mint_background_declined`."""

    constraint_id = "mint_background_declined"

    detail = (
        "a background mint is admitted only without waiting and only while it leaves capacity "
        "for other callers, and it could not be right now; nothing was queued"
    )


def classify_mint_exception(exc: BaseException) -> ProblemSpec | None:
    return classify_failure(exc) or classify_datasets_refusal(exc)
