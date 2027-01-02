"""The `withheld_by_registry` warning on a no-data answer whose facets all come from provenances the
origin catalogue does not admit.

Telling costs an unfiltered facet read, so a request runs it at most once. Role-bearing shapes are
skipped, as their indicators are DFO's and always admitted. A failed or late read leaves the answer
as it is and notes the loss, so no cache stores it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from functools import partial
from typing import Final, Protocol, runtime_checkable

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    NO_MEMBER_HAS_DATA_AT_PLACE,
    WITHHELD_BY_REGISTRY,
)
from dfo_apis.search.retrieval.units.departures import unavailable_entity_facts, warning_key
from dfo_apis.search.runtime.budgets.concurrency import current_scope
from dfo_apis.search.runtime.budgets.deadline import await_read
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import fail_open_reads
from dfo_data_tools.materialise.reads.provenance_doc import ProvenanceNameReader
from dfo_data_tools.platform.wire.named import named_capped
from search.engine.region.refs import provenance_labels
from search.engine.region.result import RegionResult, with_departure_facts

_SUBJECT_ROLE: Final = "observationAbout"

# The fan-out cancels a leg running at the deadline and serves a placeholder, so end early enough to
# queue the answer.
_HANDOFF_RESERVE_S: Final = 0.25


@runtime_checkable
class WithheldReader(ProvenanceNameReader, Protocol):
    def withheld_provenances(
        self, variables: Sequence[str], entities: Sequence[str], *, deadline: float | None = None
    ) -> tuple[str, ...]: ...


async def _source_names(
    graph: WithheldReader, withheld: Sequence[str], *, deadline: float | None
) -> tuple[str, ...]:
    labels: dict[str, str] = {}
    with fail_open_reads(
        "withheld source labels",
        budget_s=settings().fail_open_read_budget_s,
        about={"withheld": withheld},
        beside=True,
    ) as bound:
        read_bound = _earlier(bound, deadline)
        read = partial(provenance_labels, withheld, graph, deadline=read_bound)
        labels = await await_read(read, deadline=read_bound)
    return tuple(dict.fromkeys(labels[dcid] for dcid in withheld if dcid in labels))


def _earlier(bound: float, deadline: float | None) -> float:
    return bound if deadline is None else min(bound, deadline)


def elected_series(result: RegionResult) -> tuple[list[str], list[str]] | None:
    if (
        result.status != "no_data"
        or result.no_data_reason != "no_observations"
        or result.gate != NO_MEMBER_HAS_DATA_AT_PLACE
        or not result.elected_stat_vars
        or not result.flagged_match
    ):
        return None
    entities = result.flagged_match[0].resolved.entities
    if any(entity.role != _SUBJECT_ROLE for entity in entities):
        return None
    places = list(dict.fromkeys(entity.ref for entity in entities))
    if not places:
        return None
    return [ref.ref for ref in result.elected_stat_vars], places


async def with_withheld_warning(
    result: RegionResult, graph: object, *, deadline: float | None
) -> RegionResult:
    if not isinstance(graph, WithheldReader):
        return result
    series = elected_series(result)
    if series is None or not current_scope().claim_withheld_read():
        return result
    variables, places = series
    bound = None if deadline is None else deadline - _HANDOFF_RESERVE_S
    withheld: tuple[str, ...] = ()
    with fail_open_reads(
        "withheld re-read",
        budget_s=settings().fail_open_read_budget_s,
        about={"variables": variables, "places": places},
        beside=True,
    ) as scope_bound:
        read_bound = _earlier(scope_bound, bound)
        read = partial(graph.withheld_provenances, variables, places, deadline=read_bound)
        withheld = await await_read(read, deadline=read_bound)
    if not withheld:
        return result
    warning = Warning(
        code=WITHHELD_BY_REGISTRY,
        severity="warn",
        message=(
            f"No admitted source holds data for {named_capped(variables)} at {named_capped(places)}. "
            f"Sources the origin registry does not admit hold data there: {named_capped(withheld)}."
        ),
    )
    warned = dataclasses.replace(result, warnings=(*result.warnings, warning))
    assert result.flagged_match, "an eligible answer has a flagged match"
    facts = unavailable_entity_facts(
        result.flagged_match[0], unserved={(_SUBJECT_ROLE, place) for place in places}
    )
    if not facts:
        return warned
    sources = await _source_names(graph, withheld, deadline=bound)
    # A subject-only answer names places on one role, so there is one fact.
    (fact,) = facts
    return with_departure_facts(
        warned, {warning_key(warning): dataclasses.replace(fact, sources=sources)}
    )


__all__ = ["WithheldReader", "with_withheld_warning"]
