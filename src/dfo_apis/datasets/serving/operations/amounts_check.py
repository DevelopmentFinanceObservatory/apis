"""How the amounts of a stored calculation were checked: under which rules, and whether to try again.

A build of a derived version checks whether its values count the same amounts twice
(`dfo_apis.datasets.analysis.builds.shared_series`), and states in its facts how that ended
(`AMOUNTS_CHECK`). No route serves this member. It has two uses.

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
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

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
from dfo_apis.stores.database.v2_versions import Version

AMOUNTS_CHECK = "amounts_check"
MOST_TRIES = 3

_NOT_MADE: Mapping[str, object] = {
    "code": AMOUNTS_OVERLAP,
    "severity": AMOUNTS_OVERLAP_SEVERITY,
    "detail": "It could not be checked whether the same amounts are counted twice, so the figure may "
    "count some amounts twice.",
}
"""The caution of a stored version whose amounts were checked under earlier rules and cannot be
checked again."""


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
        stated = cast("Mapping[str, Any]", facts.get(AMOUNTS_CHECK) or {})
        rules = stated.get("rules", 0)
        if stated.get("tried_under", rules) != SHARED_AMOUNTS_RULES:
            return cls(rules=rules)
        at = stated.get("tried_at")
        return cls(
            rules=rules,
            tries=stated.get("tries", 0),
            tried_at=None if at is None else datetime.fromisoformat(at),
        )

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
    def document(self) -> dict[str, object]:
        stated: dict[str, object] = {"rules": self.rules}
        if self.tries:
            stated["tries"] = self.tries
        if self.tried_at is not None:
            stated |= {"tried_under": SHARED_AMOUNTS_RULES, "tried_at": self.tried_at.isoformat()}
        return stated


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
    if retryable:
        if check.tried_at is not None and check.tried_at >= began:
            return
        check = check.failed(v2_versions.database_now(tx))
        v2_versions.state_facts(tx, version_id, {AMOUNTS_CHECK: check.document})
        return
    stated = cast("list[Mapping[str, Any]]", row.facts.get("warnings") or [])
    cause = None if problem is None else certain_cause(problem)
    if cause is not None and cause in STORED_FAULTS:
        caution = stored_fault_caution(STORED_FAULTS[cause])
        others = [
            each
            for each in stated
            if each["detail"] != _NOT_MADE["detail"]
            and (each["code"] not in UNIT_NOT_AS_STATED_CODES or "inputs" in each)
        ]
        check = AmountsCheck(rules=SHARED_AMOUNTS_RULES)
        v2_versions.state_facts(
            tx, version_id, {AMOUNTS_CHECK: check.document, "warnings": [*others, caution]}
        )
        return
    warned = any(
        each["code"] == AMOUNTS_OVERLAP
        and "inputs" not in each
        and ("cause" in (each.get("params") or {}) or each["detail"] == _NOT_MADE["detail"])
        for each in stated
    )
    v2_versions.state_facts(
        tx,
        version_id,
        {
            AMOUNTS_CHECK: AmountsCheck(rules=SHARED_AMOUNTS_RULES).document,
            "warnings": stated if warned else [*stated, _NOT_MADE],
        },
    )


__all__ = ["AMOUNTS_CHECK", "MOST_TRIES", "AmountsCheck", "checked_before", "record_unmade_check"]
