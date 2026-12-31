"""The Presentation refusals that carry a log line."""

from __future__ import annotations

import pytest

from dfo_apis.presentation.wire.refusals import (
    frame_unavailable_spec,
)
from dfo_data_tools.assembler.core.ports import FrameUnavailable, FrameUnavailableReason


@pytest.mark.parametrize(
    ("reason", "logged"),
    [
        ("io", True),
        ("recipe_unreadable", True),
        ("digest_mismatch", True),
        ("recipe_pending", False),
        ("expired", False),
        ("busy", False),
    ],
)
def test_a_frame_refusal_that_names_a_server_fault_carries_a_log_line(
    reason: FrameUnavailableReason, logged: bool
):
    spec = frame_unavailable_spec(FrameUnavailable(reason=reason, detail="exemplar"))

    assert (spec.log is not None) is logged
