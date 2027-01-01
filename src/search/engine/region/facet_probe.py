"""The inputs a spec's facet options are judged over, shared by the probe and the pin refusal."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

from dfo_apis.search.models.terms.identity import IdentityFacetBinding

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.plans.elected_dataset import ElectedDatasets
    from dfo_apis.search.retrieval.plans.plan_series import PlanYears


@dataclass(frozen=True)
class FacetPins:
    """A spec's facet pins as its pin refusal judges them.

    `elected_units` is None when no election ran, so the unit request is tested as written.
    """

    bindings: Mapping[str, IdentityFacetBinding] = field(
        default_factory=lambda: MappingProxyType({})
    )
    elected_units: Mapping[str, frozenset[str]] | None = None


NO_PINS = FacetPins()


def facet_pins(
    facets: Mapping[str, IdentityFacetBinding] | None,
    *,
    elected_units: Mapping[str, frozenset[str]] | None = None,
) -> FacetPins:
    return FacetPins(bindings=MappingProxyType(dict(facets or {})), elected_units=elected_units)


@dataclass(frozen=True)
class FacetProbe:
    """What one spec's facet options are judged over.

    `probe_entities` is keyed `observationAbout` for subject statistical variables and by role name
    for role-bearing ones. `datasets` limits an index-resolved family's facets to each elected
    dataset.
    """

    sv_dcids: tuple[str, ...]
    probe_entities: Mapping[str, tuple[str, ...]]
    years: PlanYears
    pins: FacetPins = NO_PINS
    datasets: ElectedDatasets = field(default_factory=lambda: MappingProxyType({}))


def facet_probe(
    sv_dcids: Sequence[str],
    probe_entities: Mapping[str, Sequence[str]],
    *,
    years: PlanYears,
    pins: FacetPins = NO_PINS,
    datasets: ElectedDatasets | None = None,
) -> FacetProbe:
    return FacetProbe(
        sv_dcids=tuple(sv_dcids),
        probe_entities=MappingProxyType(
            {role: tuple(dcids) for role, dcids in probe_entities.items()}
        ),
        years=years,
        pins=pins,
        datasets=MappingProxyType(dict(datasets or {})),
    )


def merge_facet_probes(probes: Sequence[FacetProbe], *, years: PlanYears) -> FacetProbe:
    """One probe over every member's inputs, in first-seen order.

    Same-shape members share identity facets, so the first member's bindings stand for all.
    """
    sv_dcids = list(dict.fromkeys(sv for probe in probes for sv in probe.sv_dcids))
    entities: dict[str, list[str]] = {}
    for probe in probes:
        for role, dcids in probe.probe_entities.items():
            merged = entities.setdefault(role, [])
            merged.extend(d for d in dcids if d not in merged)
    elected: dict[str, frozenset[str]] | None = None
    for probe in probes:
        if probe.pins.elected_units is None:
            continue
        elected = elected if elected is not None else {}
        for sv, units in probe.pins.elected_units.items():
            elected[sv] = elected.get(sv, frozenset()) | units
    pins = FacetPins(bindings=probes[0].pins.bindings, elected_units=elected)
    datasets = {sv: dataset for probe in probes for sv, dataset in probe.datasets.items()}
    return facet_probe(sv_dcids, entities, years=years, pins=pins, datasets=datasets)
