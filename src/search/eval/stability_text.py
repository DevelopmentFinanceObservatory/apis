"""How a run record states how a case's samples agreed.

``sampling.stability_result`` writes the text and ``scripts/nightly_trend.py`` reads it back.
The trend runs without the search settings, so this module imports nothing of the engine.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

STABILITY_CHECK: Final = "stability"
"""The nightly's record of how a case's samples agreed: n/a on one sample, a pass when no
check outside its known failures passed on some samples and failed on others, else a fail
naming those checks."""

_PASSED = re.compile(r"answer passed (\d+) of \d+ samples")


def stability_detail(answer_passes: Sequence[bool], unstable: Sequence[str]) -> str:
    """How many samples ``answer`` passed, and the ``unstable`` checks when there are any."""
    passed = f"answer passed {sum(answer_passes)} of {len(answer_passes)} samples"
    return f"{passed}; unstable: {', '.join(unstable)}" if unstable else passed


def recorded_answer_passes(detail: str | None) -> int:
    """How many samples ``answer`` passed by a ``stability`` detail, 0 when it states none."""
    match = _PASSED.match(detail or "")
    return int(match[1]) if match else 0
