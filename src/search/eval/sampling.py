"""Adaptive sampling: when a case's first sample earns it more, and how stable its samples were.

A run takes one sample of each case first. ``wants_more_samples`` reads the gate's verdicts on
the samples so far (``gate.judge``) and says whether more samples could change one: a check
outside the case's known failures that failed, or passed only because no sample reached it,
or a known failure that passed, which is reported fixed only when it passes on every sample.
Infrastructure and a known task failure's failed run stay what they are on any number of
samples. ``scripts/eval_paired.py`` samples its head side by this rule, and the nightly
(``search.eval.sync``) samples every case by it, up to ``NIGHTLY_MAX_SAMPLES``.

``stability_result`` turns the gate's verdicts on every sample into the nightly's
``stability`` check, which its run record keeps beside the first sample's checks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Final

from search.eval.checks.base import Result, Verdict
from search.eval.gate import NOT_JUDGED, Judgement, Outcome

NIGHTLY_MAX_SAMPLES: Final = 3
"""Samples the nightly takes of a case the first sample earns more, the first included."""

NIGHTLY_SAMPLING: Final = f"first sample, extended to {NIGHTLY_MAX_SAMPLES} on a failure"
"""The nightly's sampling policy as its run manifest records it (``SAMPLING_KEY``)."""

SAMPLING_KEY: Final = "sampling"
"""The manifest environment key naming a run's sampling policy."""

STABILITY_CHECK: Final = "stability"
"""The nightly's record of how a case's samples agreed: n/a on one sample, a pass when no
check outside its known failures passed on some samples and failed on others, else a fail
naming those checks."""

_SETTLED: Final = frozenset({Outcome.PASS, Outcome.KNOWN_FAILURE, *NOT_JUDGED})


def wants_more_samples(judgements: Mapping[str, Judgement], *, known: AbstractSet[str]) -> bool:
    """Whether more samples could change a verdict in ``judgements``.

    Args:
        judgements: The gate's verdict per check on the samples taken so far.
        known: The checks in the case's ``known_failure.checks``.
    """
    return any(
        judgement.fixed
        if check in known
        else judgement.outcome not in _SETTLED or not judgement.reached
        for check, judgement in judgements.items()
    )


def unstable_checks(judgements: Mapping[str, Judgement], *, known: AbstractSet[str]) -> list[str]:
    """The checks outside ``known`` that passed on some samples and failed on others."""
    return [c for c, j in judgements.items() if c not in known and j.unstable]


def stability_result(
    judgements: Mapping[str, Judgement],
    *,
    known: AbstractSet[str],
    answer_passes: Sequence[bool],
) -> Result:
    """The ``stability`` check of a case sampled ``len(answer_passes)`` times.

    Args:
        judgements: The gate's verdict per check on every sample.
        known: The checks in the case's ``known_failure.checks``.
        answer_passes: Whether ``answer`` passed, per sample that scored it.
    """
    if len(answer_passes) < 2:
        return Result(Verdict.NA)
    unstable = unstable_checks(judgements, known=known)
    passed = f"answer passed {sum(answer_passes)} of {len(answer_passes)} samples"
    if not unstable:
        return Result(Verdict.PASS, passed)
    return Result(Verdict.FAIL, f"{passed}; unstable: {', '.join(unstable)}")
