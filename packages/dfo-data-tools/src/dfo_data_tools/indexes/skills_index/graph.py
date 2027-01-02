"""Structural graph protocols and result types, independent of `search.*`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable


class SubjectsCoverage(StrEnum):
    """The three mutually-exclusive end states of one lead dcid's subject
    collection in `SkillsGraph.node_subjects_many`. Exactly one applies
    to a given `SubjectsPage`: a lead that reached its cap did not run
    out of page budget, and one cut off by the page budget never reached
    its cap.

    Structurally identical to
    `dfo_apis.search.retrieval.clients.graph.SubjectsCoverage` by design -- both
    describe the same wire contract -- but declared independently here
    as described in the module docstring. A `SubjectsPage` from the Search
    implementation uses a member of its separate enum, so every
    comparison against a `SubjectsCoverage` member in this package is by
    value (`==`/`!=`), never by identity (`is`/`is not`).
    """

    complete = "complete"
    """The distinct subject set is complete."""

    capped = "capped"
    """More than `max_results` subjects exist; `dcids` has the first `max_results`."""

    budget_exhausted = "budget_exhausted"
    """The page budget ran out, so `dcids` is a lower bound and an empty one proves nothing."""


@dataclass(frozen=True, slots=True)
class SubjectsPage:
    dcids: tuple[str, ...]
    coverage: SubjectsCoverage


@runtime_checkable
class SkillsGraph(Protocol):
    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        """Missing nodes map to `None`. Returned nodes include every requested property, `()` if
        absent.
        """
        ...

    def node_subjects_many(
        self, dcids: Sequence[str], *, property: str, max_results: int
    ) -> dict[str, SubjectsPage]:
        """Each dcid's incoming subjects. Every requested dcid appears, an absent one with an empty
        complete page.
        """
        ...
