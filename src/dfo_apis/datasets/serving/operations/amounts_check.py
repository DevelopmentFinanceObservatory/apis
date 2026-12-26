"""How the amounts of a stored calculation were checked: under which rules, and whether to try again.

A build of a derived version checks whether its values count the same amounts twice
(`dfo_apis.datasets.analysis.builds.shared_series`), and states in its facts how that ended
(`stored_facts.CheckFacts`). It has two uses.

`rules` is the engine's `SHARED_AMOUNTS_RULES` at the build. A version that states an earlier one, or
none, was checked by rules that may have let a double count through (`checked_before`). It is built
again under its own `cv_`: in the background where it is its dataset's latest
(`staleness.StaleReason.AMOUNTS_RULES`), and before a calculation reads it as an input
(`doors.worker.v2_jobs`).

`tries` is how many builds under today's rules left the check open for a cause that a later one may
not meet, such as a graph that did not answer, and is absent where the last one settled it. The next
is due after `staleness.SCOPE_RETRY` until there were `MOST_TRIES`, and each day from then on.

A rebuild that checks a stored version always ends in a record on that version, and changes nothing
else of it but its cautions. One that gives the version again publishes the record with it. Any other
end is written by `record_unmade_check`, in the transaction that ends the job (`jobs`):

- A failure that a retry can clear counts a try. The version keeps the `rules` it was checked
  under, with `tried_under` and `tried_at` for the rules and the time of the try.
- A rebuild refused for amounts in unlike units or for years of a ratio added up (`shared_amounts.STORED_FAULTS`) is
  the last one: the version takes today's rules and a caution of that fault. No new calculation reads such a
  version (`StoredVersions.certain_fault`).
- Any other failure, and a rebuild that gives another `cv_`, is the last one: the version takes
  today's rules and the caution that the check could not be made.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime

from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES
from dfo_apis.datasets.wire.shared_amounts import (
    AMOUNTS_OVERLAP,
    AMOUNTS_OVERLAP_SEVERITY,
    STORED_FAULTS,
    certain_cause,
)
from dfo_apis.datasets.wire.warnings import (
    UNIT_NOT_AS_STATED_CODES,
    stored_fault_caution,
)
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.stored_facts import (
    Caution,
    CheckFacts,
    FindingFacts,
    FindingKind,
    Statement,
    build_facts,
)
from dfo_apis.stores.database.v2_versions import Version

MOST_TRIES = 3

_NOT_MADE = Caution(
    {
        "code": AMOUNTS_OVERLAP,
        "severity": AMOUNTS_OVERLAP_SEVERITY,
        "detail": "It could not be checked whether the same amounts are counted twice, so the figure "
        "may count some amounts twice.",
    },
    FindingFacts(kind=FindingKind.AMOUNTS_NOT_CHECKED),
)
"""The caution of a stored version whose amounts were checked under earlier rules and cannot be
checked again."""


def stored_fault(cause: str) -> Caution:
    """The caution of a stored calculation that has the fault `cause`, of `STORED_FAULTS`."""
    finding = FindingFacts(kind=FindingKind.STORED_FAULT, cause=cause)
    return Caution(stored_fault_caution(STORED_FAULTS[cause]), finding)


@dataclass(frozen=True, slots=True)
class AmountsCheck:
    """The check that a version's facts state, or the `rules` 0 of one that states none. `tries` are
    those under today's rules, and `tried_at` is when the last one failed, `None` where a build that
    gave the version left the check open."""

    rules: int = 0
    tries: int = 0
    tried_at: datetime | None = None

    @classmethod
    def of(cls, facts: Mapping[str, object]) -> AmountsCheck:
        stated = build_facts(facts).check
        if stated is None:
            return cls()
        under = stated.rules if stated.tried_under is None else stated.tried_under
        if under != SHARED_AMOUNTS_RULES:
            return cls(rules=stated.rules)
        return cls(rules=stated.rules, tries=stated.tries, tried_at=stated.tried_at)

    @classmethod
    def after(cls, stored: Version | None, *, settled: bool) -> AmountsCheck:
        """The check of a build that gives the version `stored`, or a new one, and that `settled`
        it or left it open."""
        if settled:
            return cls(rules=SHARED_AMOUNTS_RULES)
        tried = 0 if stored is None else cls.of(stored.facts).tries
        return cls(rules=SHARED_AMOUNTS_RULES, tries=min(tried + 1, MOST_TRIES))

    def failed(self, at: datetime) -> AmountsCheck:
        """This check after one more try that failed `at` a time for a cause a retry can clear."""
        return AmountsCheck(rules=self.rules, tries=min(self.tries + 1, MOST_TRIES), tried_at=at)

    @property
    def stated(self) -> CheckFacts:
        """This check as a version's facts state it."""
        return CheckFacts(
            rules=self.rules,
            tries=self.tries,
            tried_under=None if self.tried_at is None else SHARED_AMOUNTS_RULES,
            tried_at=self.tried_at,
        )


def checked_before(version: Version) -> bool:
    """Whether `version` is a calculation whose amounts were checked under earlier rules, or none."""
    return bool(version.inputs) and AmountsCheck.of(version.facts).rules < SHARED_AMOUNTS_RULES


def record_unmade_check(
    tx: Transaction,
    version_id: str,
    *,
    retryable: bool,
    began: datetime,
    problem: Mapping[str, object] | None = None,
) -> None:
    """Record on the stored `version_id` that the rebuild to check its amounts, whose job `began` then,
    did not give it again, for a cause a retry can clear (`retryable`) or not, as the module docstring
    describes. `problem` is the one that the job failed with. Tries that ran at the same time count as one. A version whose check was settled, one
    that is not a calculation, and a withdrawn one stay as they are.

    The caller has locked the job's row, and this locks the version's: a transaction locks job rows
    first, then version rows in id order."""
    row, withdrawal = v2_versions.lock_version(tx, version_id)
    if row is None or withdrawal is not None:
        return
    check = AmountsCheck.of(row.facts)
    if not checked_before(row) and not check.tries:
        return
    statement = Statement.of(row.facts)
    if retryable:
        if check.tried_at is not None and check.tried_at >= began:
            return
        failed = check.failed(v2_versions.database_now(tx))
        v2_versions.restate(tx, row, replace(statement, check=failed.stated))
        return
    stated = statement.cautions
    settled = AmountsCheck(rules=SHARED_AMOUNTS_RULES).stated
    cause = None if problem is None else certain_cause(problem)
    if cause is not None and cause in STORED_FAULTS:
        others = [
            each
            for each in stated
            if each.finding.passed_on
            or (
                each.finding.kind is not FindingKind.AMOUNTS_NOT_CHECKED
                and each.warning["code"] not in UNIT_NOT_AS_STATED_CODES
            )
        ]
        cautions = [*others, stored_fault(cause)]
        v2_versions.restate(tx, row, replace(statement, cautions=cautions, check=settled))
        return
    warned = any(
        each.finding.kind is FindingKind.AMOUNTS_NOT_CHECKED
        or (each.finding.kind is FindingKind.SERIES_FAULT and each.finding.cause is not None)
        for each in stated
        if not each.finding.passed_on
    )
    cautions = stated if warned else [*stated, _NOT_MADE]
    v2_versions.restate(tx, row, replace(statement, cautions=cautions, check=settled))


__all__ = ["MOST_TRIES", "AmountsCheck", "checked_before", "record_unmade_check", "stored_fault"]
