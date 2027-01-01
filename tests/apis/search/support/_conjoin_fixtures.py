"""Share `RegionResult` and shape fixtures across conjoin tests."""

from __future__ import annotations

from typing import Any

from dfo_apis.search.families.values.measure_families import MeasurePartition, OpenAxisFact
from dfo_apis.search.models.parts.departure import Departure
from dfo_apis.search.models.response import Resolution
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.vocab import StatusLiteral
from dfo_apis.stores.specs.issued import IdentityVersion
from search.engine.conjoin import assemble_region, combine_collapsed
from search.engine.region.result import RegionResult
from search.engine.same_shape import collapse_same_shape
from tests.apis.search.support._builders import shape_five_tuple as _shape


def region_result(
    spec,
    variable_text: str,
    *,
    status: StatusLiteral = "definite",
    earliest_index: int = 0,
    no_data_reason: str | None = None,
    extra_specs: tuple = (),
    gate: str | None = None,
    alternate_match: Spec | None = None,
    measure_partition: MeasurePartition | None = None,
    measure_siblings: tuple[MeasurePartition, ...] = (),
    open_axis_facts: tuple[OpenAxisFact, ...] = (),
) -> RegionResult:
    if status == "definite":
        specs: tuple = (spec,)
    elif status == "candidates":
        specs = (spec, *extra_specs)
    else:
        specs = ()
    return RegionResult(
        variable_text=variable_text,
        status=status,
        specs=specs,
        no_data_reason=no_data_reason,
        warnings=(),
        timing_by_step={},
        earliest_index=earliest_index,
        gate=gate,
        alternate_match=alternate_match,
        measure_partition=measure_partition,
        measure_siblings=measure_siblings,
        open_axis_facts=open_axis_facts,
    )


# Common shapes for reuse across tests
PERSON_SHAPE = _shape("Person", "count")
ECON_SHAPE = _shape("EconomicActivity", "amount", mq="Nominal")


def member_departures(region: RegionResult) -> list[tuple[str | None, str | None, str | None]]:
    """The `member_unavailable` departures of the one part `region` assembles into, each as
    its `(binding_ref, asked, shown)`."""
    return [(d.binding_ref, d.asked, d.shown) for d in _member_unavailable(region)]


def member_departure_texts(region: RegionResult) -> list[str]:
    """The texts of the `member_unavailable` departures of the one part `region` assembles
    into."""
    return [d.text for d in _member_unavailable(region)]


def _member_unavailable(region: RegionResult) -> list[Departure]:
    (part,) = assemble_region(
        region, query="", extra_warnings=[], start_ms=0, engine_build="test", max_candidates=10
    ).parts
    return [d for d in part.departures if d.code == "member_unavailable"]


def combine_regions(
    regions: list[RegionResult], *, identity_version: IdentityVersion, **options: Any
) -> tuple[Resolution, list[RegionResult]]:
    """Collapse `regions` and combine them, as the multi-part entry does."""
    reads = {
        name: options.pop(name, None)
        for name in ("set_ref_for", "facet_options_for", "scope_for", "preview_reads")
    }
    definite = [region for region in regions if region.status == "definite"]
    collapsed, residual_texts = collapse_same_shape(
        definite, identity_version=identity_version, **reads
    )
    return combine_collapsed(regions, collapsed, residual_texts, **options)
