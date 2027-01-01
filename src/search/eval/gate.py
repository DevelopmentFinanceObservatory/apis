"""The paired regression rule: one verdict per (case, check) from per-sample verdicts.

A regression needs every reached base sample to pass and a confirm round to agree. An unreached
sample is no evidence on either side. A degraded pass, or a pass on a wrong indicator or place, is
no baseline.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Literal

from search.eval.checks import ANSWER, Verdict

type Infra = Literal["run", "read"]


class Outcome(StrEnum):
    PASS = "pass"
    KNOWN_FAILURE = "known_failure"
    NEW_CASE_FAILURE = "new_case_failure"
    STRUCTURAL_FAILURE = "structural_failure"
    REGRESSION = "regression"
    UNSTABLE = "unstable"
    PRE_EXISTING = "pre_existing"
    UNVERIFIABLE_AT_BASE = "unverifiable_at_base"
    UNVERIFIABLE_BOTH = "unverifiable_both"
    WRONG_ANSWER_AT_BASE = "wrong_answer_at_base"
    INFRA = "infra"
    BASE_INCONCLUSIVE = "base_inconclusive"
    NEEDS_BASE = "needs_base"
    NEEDS_CONFIRM = "needs_confirm"


BLOCKING = frozenset(
    {
        Outcome.NEW_CASE_FAILURE,
        Outcome.STRUCTURAL_FAILURE,
        Outcome.REGRESSION,
        Outcome.UNVERIFIABLE_AT_BASE,
    }
)
"""The eval is advisory, so these decide what the PR comment reports and the exit code, not whether
the PR merges.
"""

NOT_JUDGED = frozenset({Outcome.INFRA, Outcome.BASE_INCONCLUSIVE})
"""Exit 3 unless a regression outcome exits 1."""

WRONG_ANSWER_CHECKS = frozenset({"disposition", ANSWER})
"""A base sample can pass these on a wrong answer: the right status on the wrong series."""

CONTENT_CHECKS = frozenset({"measure", "entities", "provenance"})
PENDING = frozenset({Outcome.NEEDS_BASE, Outcome.NEEDS_CONFIRM})


@dataclass(frozen=True)
class Observation:
    """One sample's result for one check."""

    verdict: Verdict
    infra: Infra | None = None
    """`"run"`: no answer after retries. `"read"`: a graph or coverage read failed."""
    request_rejected: bool = False
    degraded: bool = False
    run_failed: bool = False
    """It fails `task_outcome`, is n/a elsewhere and never counts towards fixed."""
    parts: Mapping[int, Verdict] | None = field(default=None, hash=False)
    """None when the verdict concerns the whole answer, and on a pass or n/a. Left out of the hash.
    """
    part_count: int | None = None
    """Set only on base samples of `WRONG_ANSWER_CHECKS` with `expect.parts`."""
    content: Mapping[str, Observation] = field(default_factory=dict, hash=False)
    """Set only on base samples of `WRONG_ANSWER_CHECKS`. Left out of the hash."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "content", MappingProxyType(dict(self.content)))
        if self.parts is None:
            return
        held = None if self.verdict in (Verdict.PASS, Verdict.NA) else dict(self.parts)
        object.__setattr__(self, "parts", None if held is None else MappingProxyType(held))


@dataclass(frozen=True)
class Judgement:
    outcome: Outcome
    unstable: bool = False
    fixed: bool = False
    degraded: bool = False
    reached: bool = True
    """False on a pass no head sample reached, so more samples could still fail it."""

    @property
    def blocks(self) -> bool:
        return self.outcome in BLOCKING


def judge(
    *,
    check: str,
    head: Sequence[Observation],
    base: Sequence[Observation] | None = None,
    confirm: tuple[Observation, Observation] | None = None,
    known_failure: bool = False,
    known_task_failure: bool = False,
    new_case: bool = False,
    has_base: bool = True,
) -> Judgement:
    """`has_base` False says that the run has no base side, so a check it cannot verify is no failure.
    Such a caller passes `new_case` True as well, as the nightly does. `new_case` also covers a
    check dropped from the case's known failures.
    """
    read: list[Observation] = list(head)

    def verdict(
        outcome: Outcome, *, unstable: bool = False, fixed: bool = False, reached: bool = True
    ) -> Judgement:
        degraded = any(o.degraded for o in read)
        return Judgement(
            outcome, unstable=unstable, fixed=fixed, degraded=degraded, reached=reached
        )

    if (head_infra := _head_infra(head, known_task_failure=known_task_failure)) is not None:
        return verdict(head_infra)
    head_v = [_effective(o, "head") for o in head]
    if known_failure:
        fixed = all(v == Verdict.PASS for v in head_v) and not any(o.run_failed for o in head)
        return verdict(Outcome.KNOWN_FAILURE, fixed=fixed)
    reached = [v for v in head_v if v != Verdict.UNREACHED]
    if not reached or Verdict.PASS in reached:
        return verdict(Outcome.PASS, unstable=Verdict.FAIL in reached, reached=bool(reached))
    unverified = Verdict.UNVERIFIABLE in reached
    if unverified and not has_base and check != "structural":
        return verdict(Outcome.UNVERIFIABLE_BOTH)
    if new_case:
        return verdict(Outcome.NEW_CASE_FAILURE)
    if check == "structural":
        return verdict(Outcome.STRUCTURAL_FAILURE)
    if base is None:
        return verdict(Outcome.NEEDS_BASE)
    read += base
    if any(o.infra for o in base):
        return verdict(Outcome.INFRA)
    failed = _failed_parts(head)
    reached_base = [
        (o, v) for o in base if (v := _effective(o, "base", failed=failed)) != Verdict.UNREACHED
    ]
    base_v = [v for _, v in reached_base]
    if not base_v or Verdict.FAIL in base_v:
        return verdict(Outcome.PRE_EXISTING)
    if unverified and set(base_v) == {Verdict.UNVERIFIABLE}:
        return verdict(Outcome.UNVERIFIABLE_BOTH)
    if Verdict.UNVERIFIABLE in base_v:
        return verdict(Outcome.UNVERIFIABLE_AT_BASE)
    if all(_wrong_answer(o, check=check, failed=failed) for o, _ in reached_base):
        return verdict(Outcome.WRONG_ANSWER_AT_BASE)
    if any(o.degraded for o, _ in reached_base):
        return verdict(Outcome.BASE_INCONCLUSIVE)
    if confirm is None:
        return verdict(Outcome.NEEDS_CONFIRM)
    read += confirm
    if (head_infra := _head_infra(confirm[:1], known_task_failure=known_task_failure)) is not None:
        return verdict(head_infra)
    if confirm[1].infra:
        return verdict(Outcome.INFRA)
    if _effective(confirm[0], "head") in (Verdict.PASS, Verdict.UNREACHED):
        return verdict(Outcome.UNSTABLE)
    match _effective(confirm[1], "base", failed=_failed_parts(confirm[:1])):
        case Verdict.PASS if confirm[1].degraded:
            return verdict(Outcome.BASE_INCONCLUSIVE)
        case Verdict.PASS:
            return verdict(Outcome.REGRESSION)
        case Verdict.UNVERIFIABLE:
            return verdict(Outcome.UNVERIFIABLE_AT_BASE)
    return verdict(Outcome.UNSTABLE)


def _head_infra(head: Sequence[Observation], *, known_task_failure: bool) -> Outcome | None:
    infra = {o.infra for o in head} - {None}
    if not infra:
        return None
    return Outcome.KNOWN_FAILURE if known_task_failure and infra == {"run"} else Outcome.INFRA


def _effective(
    observation: Observation,
    side: Literal["head", "base"],
    *,
    failed: AbstractSet[int] | None = None,
) -> Verdict:
    """The sample's verdict as the rule reads it: n/a is a pass.

    With `failed`, the parts the head failed on, a base sample is judged on those parts alone.
    """
    # The head runner's request may include fields the base app does not know, so its refusal says
    # nothing of the check.
    if observation.request_rejected and side == "base":
        return Verdict.UNVERIFIABLE
    if observation.verdict == Verdict.NA:
        return Verdict.PASS
    if observation.parts is None or not failed:
        return observation.verdict
    on_failed = {observation.parts.get(i, Verdict.PASS) for i in failed}
    for verdict in (Verdict.FAIL, Verdict.UNVERIFIABLE):
        if verdict in on_failed:
            return verdict
    return Verdict.UNREACHED if on_failed == {Verdict.UNREACHED} else Verdict.PASS


def _wrong_answer(observation: Observation, *, check: str, failed: AbstractSet[int] | None) -> bool:
    """`failed` None means every expected part."""
    if check not in WRONG_ANSWER_CHECKS:
        return False
    content = observation.content.values()
    if any(o.verdict == Verdict.FAIL and o.parts is None for o in content):
        return True
    if failed is None:
        failed = frozenset(range(observation.part_count or 0))
    return bool(failed) and all(
        any(o.parts is not None and o.parts.get(i) == Verdict.FAIL for o in content) for i in failed
    )


def _failed_parts(head: Iterable[Observation]) -> frozenset[int] | None:
    """None when one of them concerns the whole answer."""
    failed: set[int] = set()
    for o in head:
        if _effective(o, "head") in (Verdict.PASS, Verdict.UNREACHED):
            continue
        if o.parts is None:
            return None
        failed |= {i for i, v in o.parts.items() if v in (Verdict.FAIL, Verdict.UNVERIFIABLE)}
    return frozenset(failed)


def is_new_case(case_id: str, head_hash: str, base_hashes: Mapping[str, str] | None) -> bool:
    """`base_hashes` is None when the base corpus does not load under the head case model, which
    makes every case new.
    """
    return base_hashes is None or base_hashes.get(case_id) != head_hash


def exit_code(outcomes: Iterable[Outcome]) -> int:
    """Raises:
    ValueError: a verdict is still waiting for a run.
    """
    seen = set(outcomes)
    if waiting := seen & PENDING:
        raise ValueError(f"unresolved verdicts: {sorted(waiting)}")
    if seen & BLOCKING:
        return 1
    return 3 if seen & NOT_JUDGED else 0
