"""`Backpressure`, the base of every refusal a full executor or permit raises, and the
`Retry-After` it includes."""

from __future__ import annotations

from dfo_data_tools.platform.wire.problem import BACKPRESSURE_HEADERS, Refusal


class Backpressure(Refusal):
    """Capacity is full. Each subclass maps to retryable `service_unavailable` (503) and includes
    `Retry-After`; the base names no code, so it is no refusal by itself."""

    retryable = True
    # A ledger wait ends at `materialise_wait_seconds` (30), so a mint refused for want of
    # ledger bytes has already waited out the capacity, and its retry queues for them again. One
    # second matches the operation backlog's `Retry-After`.
    headers = BACKPRESSURE_HEADERS
