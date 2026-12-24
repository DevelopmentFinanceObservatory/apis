"""The parties a base definition says nothing of, and how a calculation reads their rows.

A definition such as aid to Kenya binds the recipient and names no provider. Its version has a row
for every provider, and the group totals are among them: DAC countries beside Germany. The version
serves those rows as published. A calculation adds, ranks or divides them, so it reads such an input
as the definition that opens the provider is read by default, with `party_totals` `left_out`:
`frames.party_totals.cut_party_totals` leaves the totals of each such party out
(`analysis.builds.build.StoredVersions`). A definition that binds a party, or states `party_totals`,
is read as it says.

A derived version computed so states `party_totals_left_out` in its facts (`TOTALS_LEFT_OUT`),
empty where nothing was left out, and hashes the reading into its id where an input had a party to
read so (`version_id.derived_version_id`). A derived version without that member was computed over
every row, and where one of its inputs leaves a party unstated its dataset is built again
(`staleness.StaleReason.PARTY_TOTALS`). A rebuild of that version by its id reads every row again.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

from dfo_apis.datasets.frames.party_totals import TRACE_KEY, open_party_roles
from dfo_apis.stores.database.v2_versions import Version
from dfo_data_tools.materialise.reads.enrichment import is_party_role

TOTALS_LEFT_OUT = TRACE_KEY
"""The member of a derived version's facts that names the group totals its inputs were read
without."""


def unstated_parties(
    version: Version, *, definition: Callable[[], Mapping[str, Any] | None]
) -> tuple[str, ...]:
    """The party roles of the base `version`'s frame that its dataset's `definition` leaves unbound
    where it states no `party_totals`, and that have several parties, in column-name order. None for
    a derived version, whose rows its own build computed. `definition` is called only where a party
    role has several parties by the version's facts."""
    if version.inputs:
        return ()
    dimensions = cast("list[Mapping[str, Any]]", version.facts.get("dimensions") or [])
    several = [
        str(dimension["name"])
        for dimension in dimensions
        if is_party_role(str(dimension["name"])) and dimension.get("count", 0) > 1
    ]
    if not several or (stated := definition()) is None or "party_totals" in stated:
        return ()
    # A public definition binds its parties in `roles`, a version 1 one in `entities`.
    bound = stated.get("roles") or stated.get("entities") or {}
    return open_party_roles({"entities": bound}, several)


def reads_without_totals(facts: Mapping[str, object]) -> bool:
    """Whether the derived version with `facts` read its inputs without the group totals of the
    parties their definitions leave unstated."""
    return TOTALS_LEFT_OUT in facts


__all__ = ["TOTALS_LEFT_OUT", "reads_without_totals", "unstated_parties"]
