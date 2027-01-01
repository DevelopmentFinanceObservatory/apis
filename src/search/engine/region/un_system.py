"""The `un_system_unavailable` warning for UN reads that could not serve, so neither a refused place
nor a failed read looks like no data.

Its params give the refused places apart from the failed variables and their names. The warning
makes no read, since UN reads have just failed. A failed read names no role, so it departs nowhere.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Final

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import UN_SYSTEM_UNAVAILABLE
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.retrieval.units.departures import (
    NO_ENTITY_WORDS,
    unavailable_entity_facts,
    warning_key,
)
from dfo_data_tools.indexes.binding.catalogue import UnBlockedPlaces
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import is_un_dcid
from dfo_data_tools.platform.wire.named import named_capped
from search.engine.region.result import RegionResult, with_departure_facts

_SUBJECT_ROLE: Final = "observationAbout"


NO_LABELS: Final[Mapping[str, str]] = MappingProxyType({})


def member_labels(specs: Iterable[Spec]) -> dict[str, str]:
    """`""` for a member the graph has no name for."""
    return {
        member.ref.ref: member.ref.label if member.ref.label != member.ref.ref else ""
        for spec in specs
        for member in spec.resolved.members
    }


def un_unavailable_warning(record: UnBlockedPlaces, *, labels: Mapping[str, str]) -> Warning | None:
    places = record.places()
    failures = record.failures()
    sentences: list[str] = []
    if places:
        sentences.append(
            f"The UN System Data Commons refused reads for {', '.join(places)}; "
            "the answer holds no UN data there."
        )
    sentences.extend(
        f"The UN System Data Commons read for {named_capped(failure.variables)} at "
        f"{named_capped(failure.places)} failed; the answer holds no UN data for them."
        for failure in failures
    )
    if not sentences:
        return None
    variables = list(
        dict.fromkeys(variable for failure in failures for variable in failure.variables)
    )
    return Warning(
        code=UN_SYSTEM_UNAVAILABLE,
        severity="warn",
        message=" ".join(sentences),
        params={
            "places": list(places),
            "variables": variables,
            "variable_labels": [labels.get(variable, "") for variable in variables],
        },
    )


def refused_places(warning: Warning) -> frozenset[str]:
    if warning.code != UN_SYSTEM_UNAVAILABLE or warning.params is None:
        return frozenset()
    places = warning.params.get("places", [])
    return frozenset(places) if isinstance(places, list) else frozenset()


def with_un_unavailable_warning(result: RegionResult, record: UnBlockedPlaces) -> RegionResult:
    specs = result.specs or result.flagged_match or ()
    warning = un_unavailable_warning(record, labels=member_labels(specs))
    if warning is None:
        return result
    warned = dataclasses.replace(result, warnings=(*result.warnings, warning))
    fact = refused_places_fact(specs, refused=refused_places(warning))
    if fact is None:
        return warned
    return with_departure_facts(warned, {warning_key(warning): fact})


def refused_places_fact(
    specs: Sequence[Spec],
    *,
    refused: frozenset[str],
    entity_words: Mapping[str, str] = NO_ENTITY_WORDS,
) -> DepartureFact | None:
    """`entity_unavailable` on the refused places the answer names as subjects, the one role UN
    indicators bind.

    None when it names none, or reads a non-UN `StatVar`, which may have values there.
    """
    if not refused or not specs or not all(_reads_only_un(spec) for spec in specs):
        return None
    facts = unavailable_entity_facts(
        specs[0],
        unserved={
            (entity.role, entity.ref)
            for entity in specs[0].resolved.entities
            if entity.role == _SUBJECT_ROLE and entity.ref in refused
        },
        entity_words=entity_words,
    )
    return facts[0] if facts else None


def _reads_only_un(spec: Spec) -> bool:
    return all(is_un_dcid(stat_var.ref.ref) for stat_var in spec.resolved.members)


__all__ = [
    "NO_LABELS",
    "member_labels",
    "refused_places",
    "refused_places_fact",
    "un_unavailable_warning",
    "with_un_unavailable_warning",
]
