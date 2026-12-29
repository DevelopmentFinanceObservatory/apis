"""Whether a preview shows a source row that an operator named as wrong
(`stores.database.withheld_rows`).

A series of a preview states what `datasets.frames.withheld` compares in a build: its variable, the
nodes of its roles, the date of each point and the source. The unit and the value take no part, so a
converted figure is found too."""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING, Final

from dfo_apis.search.models.parts.warning_codes import (
    OBSERVATIONS_BULK_FETCH_FAILED,
    OBSERVATIONS_CLIENTS_UNAVAILABLE,
    OBSERVATIONS_PROBE_FAILED,
    OBSERVATIONS_TIMED_OUT,
)
from dfo_apis.search.models.spec.observations import ObservationSeries, SpecObservations
from dfo_apis.search.models.spec.resolved_facts import MembersNotStated
from dfo_apis.search.models.spec.spec import ResolvedSpec
from dfo_apis.search.models.terms.vocab import ObservationsOmissionReason
from dfo_data_tools.indexes.code_index.model.composites import can_be_from
from dfo_data_tools.indexes.code_index.model.shared import get_index

if TYPE_CHECKING:
    # Search loads no database module when its own stores are off.
    from dfo_apis.stores.database.withheld_rows import WithheldRows


_READ_FAILED: Final[frozenset[ObservationsOmissionReason]] = frozenset(
    {
        OBSERVATIONS_BULK_FETCH_FAILED,
        OBSERVATIONS_CLIENTS_UNAVAILABLE,
        OBSERVATIONS_PROBE_FAILED,
        OBSERVATIONS_TIMED_OUT,
    }
)


def shows_one(observations: SpecObservations | None, rows: Collection[WithheldRows]) -> bool:
    """Whether a point of `observations` is one of `rows`. With no row nothing is read."""
    if not rows or observations is None:
        return False
    return any(_is_of(series, each) for series in observations.series for each in rows)


def read_failed(observations: SpecObservations) -> bool:
    """Whether the read of a preview failed, so that nothing says what its points are."""
    return observations.omitted is not None and observations.omitted.reason in _READ_FAILED


def could_show_one(resolved: ResolvedSpec, rows: Collection[WithheldRows]) -> bool:
    """Whether a preview of `resolved` that is still to come can have one of `rows`: the Spec serves
    a variable of theirs, or was read back from its wire form, which does not state its variables."""
    return serves_one(resolved, named_variables(rows))


def named_variables(rows: Collection[WithheldRows]) -> tuple[str, ...]:
    """The variables of `rows`, as `AnswerProfile.compared_variables` has them."""
    return tuple(sorted({row.stat_var for row in rows}))


def serves_one(resolved: ResolvedSpec, variables: Collection[str]) -> bool:
    """Whether `resolved` serves one of `variables`, bare dcids, or does not state what it serves."""
    if not variables:
        return False
    try:
        return any(_bare(member.ref.ref) in variables for member in resolved.members)
    except MembersNotStated:
        return True


def _is_of(series: ObservationSeries, row: WithheldRows) -> bool:
    return (
        _bare(series.stat_var.ref) == row.stat_var
        and row.nodes <= {_bare(entity.ref) for entity in series.entities}
        and (row.source is None or can_be_from(row.source, _sources(series), index=get_index()))
        and any(point.value is not None and row.covers(point.date) for point in series.points)
    )


def _sources(series: ObservationSeries) -> set[str]:
    stated = {_bare(ref.ref) for ref in series.source_refs}
    if (provenance := series.facet.get("provenance")) is not None:
        stated.add(_bare(provenance.ref))
    return stated


def _bare(ref: str) -> str:
    return ref.removeprefix("dcid:")


__all__ = ["could_show_one", "named_variables", "read_failed", "serves_one", "shows_one"]
