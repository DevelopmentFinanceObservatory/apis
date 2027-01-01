"""What a stored calculation says of its figures and the two records by which it is stated again
under its own `cv_`: how its amounts were checked, and which cautions of its inputs it repeats.

A failed check that a retry can clear counts a try; any other failure is the last, and the version
states the fault or that the check could not be made. A failed statement of the cautions is always
only a try, since an operator can lift a refusal.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime

from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES
from dfo_apis.datasets.shared_amounts import (
    AMOUNTS_OVERLAP,
    AMOUNTS_OVERLAP_SEVERITY,
    STORED_FAULTS,
    certain_cause,
    figures_unchecked_message,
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
    TriedFacts,
    build_facts,
    cautions_digest,
    cautions_of,
)
from dfo_apis.stores.database.v2_versions import Version

MOST_TRIES = 3
_NOT_MADE = Caution(
    {
        "code": AMOUNTS_OVERLAP,
        "severity": AMOUNTS_OVERLAP_SEVERITY,
        "detail": figures_unchecked_message(),
    },
    FindingFacts(kind=FindingKind.AMOUNTS_NOT_CHECKED),
)


def stored_fault(cause: str) -> Caution:
    finding = FindingFacts(kind=FindingKind.STORED_FAULT, cause=cause)
    return Caution(stored_fault_caution(STORED_FAULTS[cause]), finding)


@dataclass(frozen=True, slots=True)
class AmountsCheck:
    """The check that a version's facts state, `rules` 0 where they state none. `tried_at` is `None`
    where the last try is the build that wrote the row.
    """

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
        if settled:
            return cls(rules=SHARED_AMOUNTS_RULES)
        tried = 0 if stored is None else cls.of(stored.facts).tries
        return cls(rules=SHARED_AMOUNTS_RULES, tries=min(tried + 1, MOST_TRIES))

    def failed(self, at: datetime) -> AmountsCheck:
        return AmountsCheck(rules=self.rules, tries=min(self.tries + 1, MOST_TRIES), tried_at=at)

    @property
    def stated(self) -> CheckFacts:
        return CheckFacts(
            rules=self.rules,
            tries=self.tries,
            tried_under=None if self.tried_at is None else SHARED_AMOUNTS_RULES,
            tried_at=self.tried_at,
        )


def checked_before(version: Version) -> bool:
    return bool(version.inputs) and AmountsCheck.of(version.facts).rules < SHARED_AMOUNTS_RULES


def cautions_read(inputs: Iterable[Version]) -> dict[str, str]:
    digests = {each.version_id: cautions_digest(each.facts) for each in inputs}
    return {version_id: digest for version_id, digest in digests.items() if digest}


def states_others(inputs: Iterable[Version], *, than: Mapping[str, str]) -> bool:
    return any(cautions_digest(each.facts) != than.get(each.version_id, "") for each in inputs)


def inputs_restated(version: Version, inputs: Collection[Version]) -> bool:
    """Whether an input of `version` states other cautions than it was made with. An input whose row
    is gone is left out.
    """
    recorded = build_facts(version.facts).input_cautions
    if recorded is not None:
        return states_others(inputs, than=recorded)
    return states_others(inputs, than={}) or (
        {each.version_id for each in inputs} == {*version.inputs.values()}
        and any(each.finding.passed_on for each in cautions_of(version.facts))
    )


def tried_again(tried: TriedFacts, *, at: datetime, began: datetime | None = None) -> TriedFacts:
    """The record of the cautions after one more failed rebuild. Tries that ran at the same time
    count as one.
    """
    if began is not None and tried.tried_at is not None and tried.tried_at >= began:
        return tried
    return TriedFacts(tries=min(tried.tries + 1, MOST_TRIES), tried_at=at)


def record_unmade_check(
    tx: Transaction,
    version_id: str,
    *,
    retryable: bool,
    began: datetime,
    problem: Mapping[str, object] | None = None,
) -> None:
    """Record that the rebuild of `version_id` did not give it again.

    The caller has locked the build job's row and this locks the version's: a build job's row comes
    before version rows, which are locked in id order.
    """
    row, withdrawal = v2_versions.lock_version(tx, version_id)
    if row is None or withdrawal is not None or not row.inputs:
        return
    now = v2_versions.database_now(tx)
    statement, check = Statement.of(row.facts), AmountsCheck.of(row.facts)
    tried = tried_again(statement.cautions_tried, at=now, began=began)
    statement = replace(statement, cautions_tried=tried)
    if checked_before(row) or check.tries:
        if not retryable:
            statement = _given_up(statement, problem)
        elif check.tried_at is None or check.tried_at < began:
            statement = replace(statement, check=check.failed(now).stated)
    v2_versions.restate(tx, row, statement)


def _given_up(statement: Statement, problem: Mapping[str, object] | None) -> Statement:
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
        return replace(statement, cautions=cautions, check=settled)
    warned = any(
        each.finding.kind is FindingKind.AMOUNTS_NOT_CHECKED
        or (each.finding.kind is FindingKind.SERIES_FAULT and each.finding.cause is not None)
        for each in stated
        if not each.finding.passed_on
    )
    cautions = stated if warned else [*stated, _NOT_MADE]
    return replace(statement, cautions=cautions, check=settled)


__all__ = [
    "MOST_TRIES",
    "AmountsCheck",
    "cautions_read",
    "checked_before",
    "inputs_restated",
    "record_unmade_check",
    "states_others",
    "stored_fault",
    "tried_again",
]
