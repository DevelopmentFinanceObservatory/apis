"""How the amounts of a stored calculation were checked: under which rules, and whether to try again.

A build of a derived version checks whether its values count the same amounts twice
(`dfo_apis.datasets.analysis.builds.shared_series`), and states in its facts how that ended
(`AMOUNTS_CHECK`). No route serves this member. It has two uses.

`rules` is the engine's `SHARED_AMOUNTS_RULES` at the build. A version that states an earlier one, or
none, was checked by rules that may have let a double count through (`checked_before`). A build of
its dataset is due (`staleness.StaleReason.AMOUNTS_RULES`), and one that a definition fixes as an
input is built again under its own `cv_` before a calculation reads it, as an expired one is
(`doors.worker.v2_jobs`).

`tries` is how many builds left the check open for a cause that a later one may not meet, such as a
graph that did not answer, and is absent where the last one settled it. The next is due after
`staleness.SCOPE_RETRY` until there were `MOST_TRIES`, and each day from then on.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES
from dfo_apis.stores.database.v2_versions import Version

AMOUNTS_CHECK = "amounts_check"
MOST_TRIES = 3


@dataclass(frozen=True, slots=True)
class AmountsCheck:
    """The check that a version's facts state, or the `rules` 0 of one that states none."""

    rules: int = 0
    tries: int = 0

    @classmethod
    def of(cls, facts: Mapping[str, object]) -> AmountsCheck:
        stated = cast("Mapping[str, Any]", facts.get(AMOUNTS_CHECK) or {})
        return cls(rules=stated.get("rules", 0), tries=stated.get("tries", 0))

    @classmethod
    def after(cls, stored: Version | None, *, settled: bool) -> AmountsCheck:
        """The check of a build that gives the version `stored`, or a new one, and that `settled`
        it or left it open."""
        if settled:
            return cls(rules=SHARED_AMOUNTS_RULES)
        before = cls() if stored is None else cls.of(stored.facts)
        tried = before.tries if before.rules == SHARED_AMOUNTS_RULES else 0
        return cls(rules=SHARED_AMOUNTS_RULES, tries=min(tried + 1, MOST_TRIES))

    @property
    def document(self) -> dict[str, int]:
        return {"rules": self.rules, **({"tries": self.tries} if self.tries else {})}


def checked_before(version: Version) -> bool:
    """Whether `version` is a calculation whose amounts were checked under earlier rules, or none."""
    return bool(version.inputs) and AmountsCheck.of(version.facts).rules < SHARED_AMOUNTS_RULES


__all__ = ["AMOUNTS_CHECK", "MOST_TRIES", "AmountsCheck", "checked_before"]
