"""Judge whether an answer can have, or a preview shows, a source row an operator named as wrong.

Datasets are judged by definition and variables alone, so cached answers and picks are judged like
fresh ones. Units and values take no part, so a converted figure is found too.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from itertools import permutations
from typing import TYPE_CHECKING, Final, cast

from dfo_apis.search.models.spec.observations import ObservationSeries, SpecObservations
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityShapePin,
    IdentityShapeSchema,
)
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES, can_be_from
from dfo_data_tools.indexes.code_index.model.measure_basis import edit_basis
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.vocabulary.roles import declared_role_for

if TYPE_CHECKING:
    # Search loads no database module when its stores are off.
    from dfo_apis.stores.database.withheld_rows import WithheldRows

type Rows = frozenset[WithheldRows]
NO_ROWS: Final[Rows] = frozenset()

_OBSERVATION_ABOUT = "observationAbout"


def shows_one(observations: SpecObservations | None, rows: Collection[WithheldRows]) -> bool:
    if not rows or observations is None:
        return False
    return any(_is_of(series, each) for series in observations.series for each in rows)


def can_have_one(
    identity: BaseIdentity, served: Collection[str] | None, rows: Collection[WithheldRows]
) -> bool:
    """Where `served` is None, the dataset can serve any variable its measure does not rule out."""
    if not rows:
        return False
    names = None if served is None else set(map(_bare, served))
    of_variable = [
        row
        for row in rows
        if (_can_measure(identity, row.stat_var) if names is None else row.stat_var in names)
    ]
    if not of_variable:
        return False
    entities = {key: frozenset(map(_bare, refs)) for key, refs in identity.entities.items()}
    return any(_has_room(entities, row) for row in of_variable)


def _can_measure(identity: BaseIdentity, variable: str) -> bool:
    shape = identity.shape
    if isinstance(shape, IdentityShapePin):
        return _bare(shape.id) == variable
    listed = get_index().statvar_by_dcid(variable)
    if listed is None:
        return True
    held = (listed.population_type, listed.measured_property)
    return any(
        all(None in pair or pair[0] == pair[1] for pair in zip(stated, held, strict=True))
        for stated in _measures(identity, shape)
    )


def _measures(
    identity: BaseIdentity, shape: IdentityShapeSchema
) -> set[tuple[str | None, str | None]]:
    source = (identity.facets or {}).get("provenance")
    refs = {getattr(source, "ref", None), *getattr(source, "refs", ())}
    measures = {(shape.population_type, shape.measured_property)}
    for ref, composite in DECLARED_COMPOSITES.items():
        for recipe in composite.components if ref in refs else ():
            if recipe.basis is not None:
                measured, netting = recipe.basis
                stated = {"shape": shape.model_dump(mode="json")}
                edited = edit_basis(stated, measured_property=measured, netting_basis=netting)
                of = cast("Mapping[str, str | None]", edited["shape"])
                measures.add((of.get("population_type"), measured))
            elif recipe.measured_property is not None:
                measures.add((shape.population_type, recipe.measured_property))
    return measures


def _has_room(entities: Mapping[str, frozenset[str]], row: WithheldRows) -> bool:
    """Whether every node of `row` can have a separate role that the definition binds to it or
    leaves unbound. A row with more nodes than declared roles is taken to have room.
    """
    roles = _declared_roles(row.stat_var, entities)
    if roles is None or len(row.nodes) > len(roles):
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
    """Outside the code index, roles are known only where the definition binds `observationAbout`,
    which no variable declares beside another role.
    """
    listed = get_index().statvar_by_dcid(variable)
    if listed is not None:
        return listed.observation_properties or (_OBSERVATION_ABOUT,)
    return (_OBSERVATION_ABOUT,) if set(entities) == {_OBSERVATION_ABOUT} else None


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


__all__ = ["NO_ROWS", "Rows", "can_have_one", "shows_one"]
