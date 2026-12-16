"""The bare-id mappings an identity import publishes, reduced from its rehearsal report.

A rehearsal (`scripts/identity_pilot.py`) gives every persisted v1 reference one outcome under
its key: `{"status": "publishable", "support", "candidate"}` or `{"status": "held", "reason"}`.
`reduce_outcomes` reduces those outcomes to the mappings of bare v1 `spec_` and `ops_` ids:

- A reference made with a rendering option (`party_totals`, `without_party_totals` or
  `groupby`) is skipped, since a bare id names none.
- An old id with any reference whose status is not `publishable` maps to nothing.
- An old id whose publishable references name more than one target maps to nothing.

Each kept mapping has its target's `support`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

from dfo_apis.datasets.identities.import_v1 import Reference
from dfo_apis.datasets.wire.models.mint import fold_party_totals

type Support = Literal["single", "bytes_equal", "rows_equal"]

SUPPORTS: frozenset[str] = frozenset({"single", "bytes_equal", "rows_equal"})


@dataclass(frozen=True, slots=True)
class MappedId:
    """The identity version 2 id a bare v1 id maps to, the support the rehearsal gave it, and,
    for an `ops_` id, the identity of the stored recipes its proof covered (`recipes`,
    `ops_proof.recipes_identity`), `None` when the outcome states none."""

    new_id: str
    support: Support
    recipes: str | None = None


def _rendered(reference: Reference) -> bool:
    options = fold_party_totals(reference.options)
    return (
        "party_totals" in options
        or bool(options.get("without_party_totals"))
        or options.get("groupby") is not None
    )


@dataclass(frozen=True, slots=True)
class Reduction:
    """The outcome of `reduce_outcomes`: the kept mappings by old id, the old ids dropped for a
    reference that is not `publishable`, and those dropped for naming more than one target."""

    mapped: Mapping[str, MappedId]
    held: frozenset[str]
    ambiguous: frozenset[str]


def reduce_outcomes(
    references: Iterable[Reference], outcomes: Mapping[str, Mapping[str, Any]]
) -> Reduction:
    """The publishable bare-id mappings of `references`, from `outcomes`, the rehearsal
    report's `references` member.

    Raises:
        KeyError: `outcomes` has no outcome for a reference without rendering options.
        ValueError: a publishable outcome names a support outside `SUPPORTS`.
    """
    targets: dict[str, set[tuple[str, Support, str | None]]] = {}
    held: set[str] = set()
    for reference in references:
        if _rendered(reference):
            continue
        outcome = outcomes[reference.key]
        if outcome.get("status") != "publishable":
            held.add(reference.spec_id)
            continue
        support = outcome["support"]
        if support not in SUPPORTS:
            raise ValueError(f"reference {reference.key!r} has an unknown support {support!r}")
        recipes = outcome.get("recipes")
        targets.setdefault(reference.spec_id, set()).add(
            (
                str(outcome["candidate"]),
                cast(Support, support),
                None if recipes is None else str(recipes),
            )
        )
    mapped = {
        old: MappedId(new_id=new_id, support=support, recipes=recipes)
        for old, found in targets.items()
        if len(found) == 1 and old not in held
        for new_id, support, recipes in found
    }
    ambiguous = {old for old, found in targets.items() if len(found) > 1 and old not in held}
    return Reduction(mapped=mapped, held=frozenset(held), ambiguous=frozenset(ambiguous))


__all__ = ["SUPPORTS", "MappedId", "Reduction", "Support", "reduce_outcomes"]
