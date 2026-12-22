"""The bare-id mappings an identity import publishes, reduced from its rehearsal report.

A rehearsal (`scripts/identity_pilot.py`) gives every persisted v1 reference one outcome under
its key: `{"status": "publishable", "support", "candidate"}` or `{"status": "held", "reason"}`.
`reduce_outcomes` reduces those outcomes to the mappings of bare v1 `spec_` and `ops_` ids:

- A reference made with a rendering option (`party_totals`, `without_party_totals` or
  `groupby`) is skipped, since a bare id names none. So is one whose options are unknown
  (`Reference.options_unknown`), which says nothing of its id's other references. An old id whose
  every reference is skipped maps to nothing, and the reduction lists it (`no_bare_reference`).
- An old id with any reference of status `held` maps to nothing and is set aside, with the first of
  its references' reasons in alphabetical order.
- An old id with any other reference whose status is not `publishable`, or none, maps to
  nothing and is not set aside: it has no reason a `held_id` record can state, and the
  reduction lists it as `unpublishable`. So does an `ops_` id to which `admin prove-ops` gives
  one of its proof reasons (`ops_proof.ProofReason`, `ops_decompile.HeldReason`).
- An old id whose publishable references name more than one target maps to nothing.

Every kept mapping has its target's `support`, and every set-aside old id its reason.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

from dfo_apis.datasets.identities.import_v1 import Reference
from dfo_apis.datasets.wire.models.mint import fold_party_totals

type Support = Literal["single", "bytes_equal", "rows_equal"]
type HeldReason = Literal["no_family", "placement_error", "merge_unverified", "pinned_variable"]

SUPPORTS: frozenset[str] = frozenset({"single", "bytes_equal", "rows_equal"})
HELD_REASONS: frozenset[str] = frozenset(
    {"no_family", "placement_error", "merge_unverified", "pinned_variable"}
)


@dataclass(frozen=True, slots=True)
class MappedId:
    """The identity version 2 id a bare v1 id maps to, and the support the rehearsal gave it."""

    new_id: str
    support: Support


def names_bare_id(reference: Reference) -> bool:
    """Whether `reference` is known to name its id with no rendering option."""
    return not reference.options_unknown and not _rendered(reference)


def _rendered(reference: Reference) -> bool:
    options = fold_party_totals(reference.options)
    return (
        "party_totals" in options
        or bool(options.get("without_party_totals"))
        or options.get("groupby") is not None
    )


@dataclass(frozen=True, slots=True)
class Reduction:
    """The outcome of `reduce_outcomes`: the kept mappings by old id, the reason of every old id
    dropped for a `held` reference, and the old ids dropped for naming more than one target.
    `unpublishable` is the old ids with no `held` reference dropped for a reference with another
    status, or none. `no_bare_reference` is the old ids whose every reference has a rendering
    option or unknown options."""

    mapped: Mapping[str, MappedId]
    held: Mapping[str, HeldReason]
    ambiguous: frozenset[str]
    unpublishable: frozenset[str] = frozenset()
    no_bare_reference: frozenset[str] = frozenset()


def reduce_outcomes(
    references: Iterable[Reference], outcomes: Mapping[str, Mapping[str, Any]]
) -> Reduction:
    """The publishable bare-id mappings of `references`, from `outcomes`, the rehearsal
    report's `references` member.

    Raises:
        KeyError: `outcomes` has no outcome for a reference without rendering options.
        ValueError: a publishable outcome names a support outside `SUPPORTS`, or a set-aside
            `spec_` id's outcome a reason outside `HELD_REASONS`.
    """
    targets: dict[str, set[tuple[str, Support]]] = {}
    held: dict[str, HeldReason] = {}
    dropped: set[str] = set()
    skipped: set[str] = set()
    bare: set[str] = set()
    for reference in references:
        if not names_bare_id(reference):
            skipped.add(reference.spec_id)
            continue
        bare.add(reference.spec_id)
        outcome = outcomes[reference.key]
        status = outcome.get("status")
        if (
            status == "held"
            and reference.spec_id.startswith("ops_")
            and (outcome["reason"] not in HELD_REASONS)
        ):
            # `admin prove-ops` gives an op-spec id a proof reason (`ops_proof`), which no
            # `held_id` record states.
            dropped.add(reference.spec_id)
            continue
        if status == "held":
            reason = outcome["reason"]
            if reason not in HELD_REASONS:
                raise ValueError(f"reference {reference.key!r} has an unknown reason {reason!r}")
            known = held.get(reference.spec_id)
            held[reference.spec_id] = min(reason, known or reason)
            continue
        if status != "publishable":
            dropped.add(reference.spec_id)
            continue
        support = outcome["support"]
        if support not in SUPPORTS:
            raise ValueError(f"reference {reference.key!r} has an unknown support {support!r}")
        targets.setdefault(reference.spec_id, set()).add(
            (str(outcome["candidate"]), cast(Support, support))
        )
    mapped = {
        old: MappedId(new_id=new_id, support=support)
        for old, found in targets.items()
        if len(found) == 1 and old not in held and old not in dropped
        for new_id, support in found
    }
    ambiguous = {
        old
        for old, found in targets.items()
        if len(found) > 1 and old not in held and old not in dropped
    }
    return Reduction(
        mapped=mapped,
        held=held,
        ambiguous=frozenset(ambiguous),
        unpublishable=frozenset(dropped - held.keys()),
        no_bare_reference=frozenset(skipped - bare),
    )


__all__ = [
    "HELD_REASONS",
    "SUPPORTS",
    "HeldReason",
    "MappedId",
    "Reduction",
    "Support",
    "names_bare_id",
    "reduce_outcomes",
]
