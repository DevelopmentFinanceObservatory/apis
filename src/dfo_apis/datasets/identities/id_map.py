"""Reduces an identity import's rehearsal report to the bare `spec_` and `ops_` id mappings it
publishes. A bare id names no rendering option, so references made with one are skipped. Any other
reference that is `held` or unpublishable, or a second target, drops the id.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

from dfo_apis.datasets.identities.import_v1 import Reference
from dfo_apis.datasets.models.options import fold_party_totals

type Support = Literal["single", "bytes_equal", "rows_equal"]
type HeldReason = Literal["no_family", "placement_error", "merge_unverified", "pinned_variable"]

SUPPORTS: frozenset[str] = frozenset({"single", "bytes_equal", "rows_equal"})
HELD_REASONS: frozenset[str] = frozenset(
    {"no_family", "placement_error", "merge_unverified", "pinned_variable"}
)


@dataclass(frozen=True, slots=True)
class MappedId:
    new_id: str
    support: Support


def names_bare_id(reference: Reference) -> bool:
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
    """`unpublishable` ids have a reference no `held_id` record can state a reason for.
    `no_bare_reference` ids have only references with rendering options or unknown ones.
    """

    mapped: Mapping[str, MappedId]
    held: Mapping[str, HeldReason]
    ambiguous: frozenset[str]
    unpublishable: frozenset[str] = frozenset()
    no_bare_reference: frozenset[str] = frozenset()


def reduce_outcomes(
    references: Iterable[Reference], outcomes: Mapping[str, Mapping[str, Any]]
) -> Reduction:
    """Raises:
    KeyError: `outcomes` lacks a reference without rendering options.
    ValueError: A support or held reason is not a recognised one.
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
            # No `held_id` record can state an `admin prove-ops` proof reason.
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
