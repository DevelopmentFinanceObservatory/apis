"""The parties a base definition says nothing of, and how a calculation reads their rows.

A definition such as aid to Kenya binds the recipient and names no provider. Its version has a row
for every provider, and the group totals are among them: DAC countries beside Germany. The version
serves those rows as published. A calculation adds, ranks or divides them, so it reads such an input
as the definition that opens the provider is read by default, with `party_totals` `left_out`:
`frames.party_totals.cut_party_totals` leaves the totals of each such party out
(`analysis.builds.build.StoredVersions`). A party the definition binds is read as it says, and so is
one it opens: `party_totals` speaks of the parties in `open_roles` alone, so a definition that opens
the recipient and keeps its totals still says nothing of the provider. A dataset that leaves party
totals out was built without those of every unbound party, so nothing is left to cut.

A derived version computed so states `party_totals_left_out` in its facts (`TOTALS_LEFT_OUT`),
empty where nothing was left out, and hashes the reading into its id where an input had a party to
read so (`version_id.derived_version_id`). A derived version without that member was computed over
every row, and where one of its inputs leaves a party unstated its dataset is built again
(`staleness.StaleReason.PARTY_TOTALS`). A rebuild of that version by its id reads every row again.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, cast

from dfo_apis.datasets.frames.party_totals import TRACE_KEY, open_party_roles
from dfo_apis.stores.database.v2_versions import Version
from dfo_data_tools.materialise.reads.enrichment import is_party_role
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis

TOTALS_LEFT_OUT = TRACE_KEY
"""The member of a derived version's facts that names the group totals its inputs were read
without."""

YEARS_REPORTED = "years_reported"
"""The member of a derived version's facts that holds the years each donor of an average over years,
or of a change between two, reported in (`analysis.builds.absent_years`), by base version and donor, empty where none was read.
A version without it read the years with a row alone."""

SUMS_COVER_YEARS = "sums_cover_years"
"""The member of a derived version's facts that says its sums over years cover the years without a
row that count as zero (`analysis.builds.absent_years`). A version without it is labelled by the
years with a row alone."""


def unstated_parties(
    version: Version, *, definition: Callable[[], Mapping[str, Any] | None]
) -> tuple[str, ...]:
    """The party roles of the base `version`'s frame that its dataset's `definition` leaves unbound
    and says nothing of, and that have several parties, in column-name order. None for a derived
    version, whose rows its own build computed, and for a dataset built without party totals.
    `definition` is called only where a party role has several parties by the version's facts."""
    if version.inputs:
        return ()
    dimensions = cast("list[Mapping[str, Any]]", version.facts.get("dimensions") or [])
    several = [
        str(dimension["name"])
        for dimension in dimensions
        if is_party_role(str(dimension["name"])) and dimension.get("count", 0) > 1
    ]
    if not several or (stated := definition()) is None or stated.get("party_totals") == "left_out":
        return ()
    # A public definition binds its parties in `roles`, a version 1 one in `entities`.
    bound = stated.get("roles") or stated.get("entities") or {}
    kept = parties_read_with_totals(stated)
    return tuple(
        role
        for role in open_party_roles({"entities": bound}, several)
        if role_key_axis(role) not in kept
    )


def parties_read_with_totals(definition: Mapping[str, Any]) -> frozenset[RoleAxis]:
    """The flow axes of the parties the base `definition` opens and keeps the group totals of,
    which a calculation reads with them."""
    if definition.get("party_totals") != "kept":
        return frozenset()
    axes = map(role_key_axis, definition.get("open_roles") or ())
    return frozenset(axis for axis in axes if axis is not None)


def averages(step: Mapping[str, Any]) -> bool:
    """Whether the canonical `step` makes a mean, takes the lowest value or states a change between
    two years, which a year without a row changes where it counts as zero
    (`analysis.builds.absent_years`)."""
    return step.get("op") == "growth" or step.get("operation") in ("mean", "min")


def _adds_years(step: Mapping[str, Any]) -> bool:
    """Whether the canonical `step` may make a sum over years."""
    if step.get("op") == "aggregate":
        return step.get("period") == "all" and step.get("operation") == "sum"
    return (
        step.get("op") == "rank"
        and step.get("operation", "sum") == "sum"
        and not step.get("per_period")
    )


def states_absent_years(steps: Iterable[Mapping[str, Any]], facts: Mapping[str, object]) -> bool:
    """Whether a derived version of the canonical `steps` with `facts` says how it counts the years
    without a row, as every build states, where that may change its rows."""
    return all(
        (YEARS_REPORTED in facts or not averages(step))
        and (SUMS_COVER_YEARS in facts or not _adds_years(step))
        for step in steps
    )


def reads_without_totals(facts: Mapping[str, object]) -> bool:
    """Whether the derived version with `facts` read its inputs without the group totals of the
    parties their definitions leave unstated."""
    return TOTALS_LEFT_OUT in facts


__all__ = [
    "SUMS_COVER_YEARS",
    "TOTALS_LEFT_OUT",
    "YEARS_REPORTED",
    "parties_read_with_totals",
    "reads_without_totals",
    "states_absent_years",
    "unstated_parties",
]
