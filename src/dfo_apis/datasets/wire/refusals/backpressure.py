from __future__ import annotations

from dfo_data_tools.platform.wire.problem import BACKPRESSURE_HEADERS, Refusal


class Backpressure(Refusal):
    """Capacity is full. Each subclass maps to retryable `service_unavailable` (503) and includes
    `Retry-After`; the base names no code, so it is no refusal by itself."""

    retryable = True
    # A refused ledger wait has already waited `materialise_wait_seconds`, so a short retry is
    # enough.
    headers = BACKPRESSURE_HEADERS
