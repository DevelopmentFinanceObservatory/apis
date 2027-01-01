from __future__ import annotations

from dfo_apis.search.families.series.facts import read_constraints, read_unresolved_constraints
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.bound_values import shape_population_arcs


def shape_disagreement_props(shape_draft: ShapeDraft) -> set[str]:
    """Constraint properties with several values across all members.

    Every member counts, since a place-scoped taxonomy can omit one with a distinct value.
    """
    observed: dict[str, set[str]] = {}
    for arcs in shape_population_arcs(shape_draft).values():
        for prop_dcid, value_dcid in read_constraints(arcs).items():
            observed.setdefault(prop_dcid, set()).add(value_dcid)
    return {
        slot.property_dcid
        for slot in shape_draft.slot_keys
        if slot.property_dcid is not None and len(observed.get(slot.property_dcid, set())) > 1
    }


def _is_honest_representative(
    constraints: dict[str, str],
    disagreement_props: set[str],
    elected_bound_values: dict[str, list[str]],
    unresolved: frozenset[str] = frozenset(),
) -> bool:
    """Any value on an unbound axis is fabricated specificity, and an unresolved arc counts as one."""
    for prop in disagreement_props:
        if prop in unresolved:
            return False
        value = constraints.get(prop)
        if value is None:
            continue
        allowed = elected_bound_values.get(prop)
        if allowed is None or value not in allowed:
            return False
    return True


def shape_bare_representative(shape_draft: ShapeDraft) -> str | None:
    """A member silent on every disagreement axis, or `None`."""
    population = shape_population_arcs(shape_draft)
    if not population:
        return None

    disagreement_props = shape_disagreement_props(shape_draft)
    if not disagreement_props:
        return next(iter(population))

    for sv_dcid, arcs in population.items():
        if _is_honest_representative(
            read_constraints(arcs), disagreement_props, {}, read_unresolved_constraints(arcs)
        ):
            return sv_dcid
    return None


def shape_agreement_representative(
    shape_draft: ShapeDraft,
    elected_bound_values: dict[str, list[str]],
) -> str | None:
    """A member that agrees with the elected bindings and claims nothing more, else a bare one."""
    population = shape_population_arcs(shape_draft)
    if not population:
        return None

    disagreement_props = shape_disagreement_props(shape_draft)
    if not disagreement_props:
        return next(iter(population))

    shared = disagreement_props & set(elected_bound_values)
    if shared:
        for sv_dcid, arcs in population.items():
            constraints = read_constraints(arcs)
            if shared & set(constraints) and _is_honest_representative(
                constraints,
                disagreement_props,
                elected_bound_values,
                read_unresolved_constraints(arcs),
            ):
                return sv_dcid

    for sv_dcid, arcs in population.items():
        if _is_honest_representative(
            read_constraints(arcs), disagreement_props, {}, read_unresolved_constraints(arcs)
        ):
            return sv_dcid
    return None
