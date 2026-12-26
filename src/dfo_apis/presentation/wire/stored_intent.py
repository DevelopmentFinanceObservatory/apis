"""A refusal of a revision's stored intent, raised by a route that replays it.

The render routes (`dfo_apis.presentation.doors.render`) and a share slot's reads
(`dfo_apis.presentation.shares.slots.serve_on_slot_frame`) draw a stored revision's intent, which
their caller cannot change. Each runs the draw inside `replaying_stored_intent`, so an
`AssemblerRefusal` leaves it as `StoredIntentRefused`. The components door's classifier
(`dfo_apis.presentation.wire.drawing_refusal.classify_components_exception`) classifies such a refusal as
the one it wraps and states the `retry_mode` of a refusal of a stored intent
(`dfo_apis.presentation.wire.refusals.retry_mode`): `do_not_retry` where a request's refusal would state
`correct_and_retry`.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from dfo_data_tools.assembler.core.errors import AssemblerRefusal

__all__ = ["StoredIntentRefused", "replaying_stored_intent"]


class StoredIntentRefused(Exception):
    """A replay refused the revision's stored intent. `refusal` is what the replay raised
    (`replaying_stored_intent`)."""

    def __init__(self, refusal: AssemblerRefusal) -> None:
        self.refusal = refusal
        super().__init__(str(refusal))


@contextmanager
def replaying_stored_intent() -> Generator[None]:
    """Re-raises an `AssemblerRefusal` raised inside as `StoredIntentRefused`."""
    try:
        yield
    except AssemblerRefusal as exc:
        raise StoredIntentRefused(exc) from exc
