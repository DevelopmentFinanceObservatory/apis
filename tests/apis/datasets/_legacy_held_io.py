"""Track a legacy derived file's held bytes in the task sending the response."""

from contextvars import ContextVar

import pytest
from starlette.types import Send

from dfo_apis.datasets.admission.ledger import HandedBytes
from dfo_apis.datasets.doors.computed.derived import HeldFileResponse


def watch_legacy_file_sends(monkeypatch: pytest.MonkeyPatch) -> ContextVar[HandedBytes | None]:
    sending: ContextVar[HandedBytes | None] = ContextVar("held_io_sending", default=None)
    stream_response = HeldFileResponse.stream_response

    async def watched(self: HeldFileResponse, send: Send) -> None:
        token = sending.set(self._release)
        try:
            await stream_response(self, send)
        finally:
            sending.reset(token)

    monkeypatch.setattr(HeldFileResponse, "stream_response", watched)
    return sending
