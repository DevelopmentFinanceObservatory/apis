"""Whether an answer can have a source row that an operator named as wrong
(`stores.database.withheld_rows`), and whether a preview shows one.

`can_have_one` judges a Spec by its definition and the variables it serves. No data is read, so an
answer from the cache, a candidate and a near match are judged like a fresh answer. The years and the
source take no part. An answer over some years can still state how far all the data go, and one that
pins no source can read another source over other years.

`shows_one` judges a preview. A series states what `datasets.frames.withheld` compares in a build:
its variable, the nodes of its roles, the date of each point and the source. The unit and the value
take no part, so a converted figure is found too."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from itertools import permutations
from typing import TYPE_CHECKING

from dfo_apis.search.models.spec.observations import ObservationSeries, SpecObservations
from dfo_apis.search.models.spec.spec import ResolvedSpec, Spec
from dfo_data_tools.indexes.code_index.model.composites import can_be_from
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.vocabulary.roles import declared_role_for

if TYPE_CHECKING:
    # Search loads no database module when its own stores are off.
    from dfo_apis.stores.database.withheld_rows import WithheldRows

_OBSERVATION_ABOUT = "observationAbout"


def shows_one(observations: SpecObservations | None, rows: Collection[WithheldRows]) -> bool:
    """Whether a point of `observations` is one of `rows`. With no row nothing is read."""
    if not rows or observations is None:
        return False
    return any(_is_of(series, each) for series in observations.series for each in rows)


def can_have_one(spec: Spec, rows: Collection[WithheldRows]) -> bool:
    """Whether the data of `spec` can have one of `rows`: it serves the row's variable, and its
    definition leaves a role for each node of the row (`_has_room`). A Spec that does not state its
    variables is judged by its places alone. With no row nothing is read."""
    if not rows:
        return False
    served = spec.resolved.served_variables
    names = None if served is None else set(map(_bare, served))
    of_variable = [row for row in rows if names is None or row.stat_var in names]
    if not of_variable:
        return False
    entities = {
        key: frozenset(map(_bare, refs)) for key, refs in spec.definition.identity.entities.items()
    }
    return any(_has_room(entities, row) for row in of_variable)


def _has_room(entities: Mapping[str, frozenset[str]], row: WithheldRows) -> bool:
    """Whether a source row with every node of `row` can be of a definition that binds `entities`.

    A source row has one node in each role its variable declares. So each node of `row` needs a
    role of its own, one that the definition binds to that node or leaves unbound. A key that names
    no declared role binds none."""
    roles = _declared_roles(row.stat_var, entities)
    if roles is None:
        return True
    bound: dict[str, frozenset[str]] = {}
    for key, refs in entities.items():
        if (role := declared_role_for(key, roles)) is not None:
            bound[role] = bound.get(role, frozenset()) | refs
    seatings = permutations(roles, len(row.nodes))
    return any(
        all(
            role not in bound or node in bound[role]
            for node, role in zip(row.nodes, seats, strict=True)
        )
        for seats in seatings
    )


def _declared_roles(
    variable: str, entities: Mapping[str, frozenset[str]]
) -> tuple[str, ...] | None:
    """The roles `variable` declares, None where they are not known. For a variable outside the code
    index they are known only where the definition binds `observationAbout`, which no variable
    declares beside another role (`dfo_data_tools.platform.vocabulary.declared_roles`)."""
    listed = get_index().statvar_by_dcid(variable)
    if listed is not None:
        return listed.observation_properties or (_OBSERVATION_ABOUT,)
    return (_OBSERVATION_ABOUT,) if set(entities) == {_OBSERVATION_ABOUT} else None


def named_variables(rows: Collection[WithheldRows]) -> tuple[str, ...]:
    """The variables of `rows`, as `AnswerProfile.compared_variables` has them."""
    return tuple(sorted({row.stat_var for row in rows}))


def serves_one(resolved: ResolvedSpec, variables: Collection[str]) -> bool:
    """Whether `resolved` serves one of `variables`, bare dcids, or does not state what it serves."""
    if not variables:
        return False
    served = resolved.served_variables
    return served is None or any(_bare(ref) in variables for ref in served)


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


__all__ = ["can_have_one", "named_variables", "serves_one", "shows_one"]
