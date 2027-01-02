"""Derives which UN variable stands for each superseded base variable: the successor agency's
variable with the same indicator code and constraint pairs, order ignored.

Every superseded variable stays withheld, with or without a successor. A variable DFO publishes has
no row, since DFO's data stands.
"""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from typing import Final

from dfo_data_tools.indexes.origin_catalogue.tables.registry import (
    ConstraintKey,
    Registry,
    UnAgency,
    UnSupersededProvenance,
)
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnMirror


@dataclass(frozen=True, slots=True)
class Successors:
    """The successor table. `rows` maps a superseded variable to its UN successor or `None`.
    `ambiguous` are those two UN variables match, which the job refuses.
    """

    rows: Mapping[str, str | None]
    twins: int = 0
    reordered: int = 0
    series_excluded: int = 0
    unmatched: int = 0
    held_by_dfo: int = 0
    ambiguous: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


EMPTY_SUCCESSORS: Final = Successors(rows={})


def derive_successors(
    registry: Registry,
    *,
    withheld_variables: Set[str],
    dfo_variables: Set[str],
    mirror: UnMirror,
) -> Successors:
    supersessions = registry.un_supersessions()
    if not supersessions:
        return EMPTY_SUCCESSORS
    keyed = {
        supersession.provenance: _by_constraint_key(supersession, agency, mirror)
        for supersession, agency in supersessions
    }
    rows: dict[str, str | None] = {}
    ambiguous: dict[str, tuple[str, ...]] = {}
    twins = reordered = series_excluded = unmatched = held_by_dfo = 0
    for variable in sorted(withheld_variables):
        for supersession, agency in supersessions:
            suffix = supersession.variable_suffix(variable)
            if suffix is None:
                continue
            if variable in dfo_variables:
                held_by_dfo += 1
                break
            matched = keyed[supersession.provenance].get(supersession.constraint_key(suffix), ())
            if len(matched) > 1:
                rows[variable] = None
                ambiguous[variable] = matched
            elif not matched:
                rows[variable] = None
                unmatched += 1
            elif (successor := matched[0]) in mirror.excluded_variables:
                rows[variable] = None
                series_excluded += 1
            else:
                rows[variable] = successor
                if successor == f"{agency.id_prefix}{suffix}":
                    twins += 1
                else:
                    reordered += 1
            break
    return Successors(
        rows=rows,
        twins=twins,
        reordered=reordered,
        series_excluded=series_excluded,
        unmatched=unmatched,
        held_by_dfo=held_by_dfo,
        ambiguous=ambiguous,
    )


def _by_constraint_key(
    supersession: UnSupersededProvenance, agency: UnAgency, mirror: UnMirror
) -> dict[ConstraintKey, tuple[str, ...]]:
    """Admitted and excluded variables alike."""
    found: dict[ConstraintKey, list[str]] = {}
    prefix = agency.id_prefix
    for dcid in sorted((*mirror.variables, *mirror.excluded_variables)):
        if dcid.startswith(prefix):
            found.setdefault(supersession.constraint_key(dcid[len(prefix) :]), []).append(dcid)
    return {key: tuple(dcids) for key, dcids in found.items()}


def unheld_successors(rows: Mapping[str, str | None], mirror: UnMirror) -> list[str]:
    """Rows naming a successor that `mirror` does not admit."""
    return sorted(
        variable
        for variable, successor in rows.items()
        if successor is not None and successor not in mirror.variables
    )


__all__ = ["EMPTY_SUCCESSORS", "Successors", "derive_successors", "unheld_successors"]
