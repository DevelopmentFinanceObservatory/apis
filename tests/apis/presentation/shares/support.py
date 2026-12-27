"""Offline fakes for share operations."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime

from dfo_apis.datasets.admission.allowance import AllowanceExhausted, AllowanceKind
from dfo_apis.presentation.reads.newest_frames import NewestPending, NewestUnreplayable
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable, ResolvedFrame
from dfo_data_tools.assembler.testing.fakes import FakeFrameStore
from dfo_data_tools.assembler.testing.frames import (
    build_resolved_frame,
    malaria_ethiopia_frame_ref,
    malaria_ethiopia_rows,
)
from dfo_data_tools.platform.wire.caller import Caller


class Allowances:
    """An `AllowanceLedger` that admits `limit` spends of each kind per caller and records each
    unit held. `spent` lists the share units, `cards` the card units."""

    def __init__(self, *, limit: int) -> None:
        self.limit = limit
        self.held: list[tuple[str, AllowanceKind]] = []

    @property
    def spent(self) -> list[tuple[str, AllowanceKind]]:
        return [unit for unit in self.held if unit[1] == AllowanceKind.share]

    @property
    def cards(self) -> list[tuple[str, AllowanceKind]]:
        return [unit for unit in self.held if unit[1] == AllowanceKind.card]

    def spend(self, caller: Caller, kind: AllowanceKind, now: datetime) -> None:
        if self.held.count((caller.key, kind)) >= self.limit:
            raise AllowanceExhausted(kind=kind, limit=self.limit, now=now)
        self.held.append((caller.key, kind))

    def refund(self, caller: Caller, kind: AllowanceKind, now: datetime) -> None:
        self.held.remove((caller.key, kind))


STORED = malaria_ethiopia_frame_ref()
MOVED = FrameRef(spec_id=STORED.spec_id, content_version="cv_" + "b" * 32)
_UNREADABLE = FrameRef(spec_id=STORED.spec_id, content_version="cv_" + "e" * 32)
_MOVED_BY = 1000.0
_START = datetime(2026, 10, 28, 9, 0, tzinfo=UTC)


def _rendering(frame_ref: FrameRef) -> dict[str, object]:
    """The rendering `frame_ref` resolves as, which a card made on it records."""
    return {"base_content_version": frame_ref.content_version, "minting": None}


def _frame(frame_ref: FrameRef, *, moved_by: float = 0.0) -> ResolvedFrame:
    frame = build_resolved_frame(
        frame_ref=frame_ref,
        role_keys=("recipient",),
        rows=[
            {**row, "recipient": "country/ETH", "value": row["value"] + moved_by}
            for row in malaria_ethiopia_rows()
        ],
        labels={"country/ETH": "Ethiopia"},
        retrieved_on=date(2026, 10, 6),
    )
    return dataclasses.replace(frame, rendering=_rendering(frame_ref))


class _Newest:
    """`NewestFrames` answering `answer`: `None` for the frame asked about, a frame, a
    `NewestPending`, or an exception to raise. Records every frame asked about and the
    rendering it was asked under, and calls `during` once, as another read arriving while the
    check runs."""

    def __init__(self) -> None:
        self.answer: FrameRef | NewestPending | NewestUnreplayable | Exception | None = None
        self.asked: list[FrameRef] = []
        self.renderings: list[Mapping[str, object] | None] = []
        self.during: Callable[[], None] | None = None

    def newest(
        self, frame: FrameRef, *, rendering: Mapping[str, object] | None
    ) -> FrameRef | NewestPending | NewestUnreplayable:
        self.asked.append(frame)
        self.renderings.append(rendering)
        if (during := self.during) is not None:
            self.during = None
            during()
        if isinstance(self.answer, Exception):
            raise self.answer
        return frame if self.answer is None else self.answer


class _Clock:
    def __init__(self) -> None:
        self.at = _START

    def __call__(self) -> datetime:
        return self.at


class _RefusingFrameStore(FakeFrameStore):
    """Raises `refusals[frame_ref]` for a frame it holds there, `_UNREADABLE` a frame that cannot
    be loaded."""

    def __init__(self) -> None:
        super().__init__()
        self.loads: list[FrameRef] = []
        self.refusals: dict[FrameRef, Exception] = {
            _UNREADABLE: FrameUnavailable(reason="missing_rendering", detail="exemplar")
        }

    def load(self, *, frame_ref: FrameRef) -> ResolvedFrame:
        self.loads.append(frame_ref)
        if frame_ref in self.refusals:
            raise self.refusals[frame_ref]
        return super().load(frame_ref=frame_ref)


def stated(resp) -> tuple[str, str, str]:
    body = resp.json()
    assert resp.headers["x-dfo-freshness"] == body["freshness"]
    return body["freshness"], body["frame"]["content_version"], body["mode"]
