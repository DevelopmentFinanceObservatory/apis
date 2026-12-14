"""Each route `ResolvedSpec.price_bases` lists reaches its basis, and a unit request at a basis
the list leaves out refuses. The fixture is a convertible pair of series under the DAC
recipe (`test_resubmit_promote_elected_unit_narrowing`), the control a known-convertible DAC
answer: with Kenya's deflator loaded it reaches constant prices by unit request, and with a
deflator for Uganda alone it lists current prices alone and a constant-price request
refuses. The fixture's members, republished in real terms, give the unit option a series to
serve."""

from __future__ import annotations

from typing import Literal

import pytest

import dfo_apis.search.resolve.records.spec.spec_build as spec_build_module
import tests.apis.search.resolve.resubmit.test_resubmit_promote_elected_unit_narrowing as narrowing
from dfo_apis.search.binding.price_bases import served_prices
from dfo_apis.search.families.values.measure_families import MeasurePartition
from dfo_apis.search.models.doors.request import (
    ResubmitIdentityPayload,
)
from dfo_apis.search.models.spec.resolved_facts import (
    PriceBasisRoute,
)
from dfo_apis.search.models.terms.identity import (
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_apis.search.resolve.records.spec.spec_build import _measure_alternatives
from dfo_apis.search.retrieval.units.conversion_catalogue import bound_conversion_catalogue
from dfo_data_tools.indexes.code_index.model.types import (
    MeasureAxis,
    MeasureIndex,
    MeasurePartitionLabel,
    MeasureValueRow,
)
from tests.apis.search.resolve.resubmit.test_resubmit_promote_elected_unit_narrowing import (
    ENTITY,
    SV_A,
    SV_B,
    UGANDA,
    YEAR,
    conversion_catalogue,
    conversion_resubmit,
)
from tests.data_tools.materialise._rate_table_support import CONVERTIBLE_STAT_VAR_ARCS

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_BASE_YEAR = int(YEAR)
_DEFLATORS = {ENTITY: {_BASE_YEAR: 100.0}}
_ELSEWHERE = {UGANDA: {_BASE_YEAR: 100.0}}
"""A deflator table holding Uganda alone, so Kenya's rows convert to no constant price."""


def _resolve(prices: Literal["current", "constant"] | None, *, deflated: bool) -> RegionResult:
    """The fixture resubmitted with no unit request (`prices` None) or with a US dollar
    request at `prices`, under a catalogue holding deflators when `deflated`."""
    fixture = conversion_resubmit(currency="USD", deflators=_DEFLATORS if deflated else _ELSEWHERE)
    facets = (
        None
        if prices is None
        else {
            "unit": IdentityFacetValueRequest(
                request=IdentityUnitRequest(
                    currency="USD",
                    prices=prices,
                    base_year=_BASE_YEAR if prices == "constant" else None,
                )
            )
        }
    )
    resubmit = fixture.__class__(
        inp=ResubmitIdentityPayload(
            identity=fixture.inp.identity.model_copy(update={"facets": facets})
        ),
        graph=fixture.graph,
        sdmx=fixture.sdmx,
        coverage=fixture.coverage,
        options=fixture.options,
    )
    catalogue = conversion_catalogue(
        {"USD": frozenset({_BASE_YEAR}), "EUR": frozenset({_BASE_YEAR})},
        deflator_years={(ENTITY if deflated else UGANDA): frozenset({_BASE_YEAR})},
    )
    with bound_conversion_catalogue(catalogue):
        return resubmit.resolve()


def _routes(region: RegionResult) -> list[PriceBasisRoute]:
    assert region.status == "definite", region.no_data_reason
    routes = region.specs[0].resolved.price_bases
    assert routes is not None
    return routes


@pytest.mark.parametrize("deflated", [True, False], ids=["deflated", "no-deflators"])
def test_each_listed_route_reaches_its_basis_and_an_omitted_basis_refuses(
    deflated: bool,
) -> None:
    routes = _routes(_resolve(None, deflated=deflated))
    listed = {route.prices for route in routes}

    # The control: deflators make constant prices reachable by unit request.
    assert (PriceBasisRoute(prices="constant", via="unit_request") in routes) == deflated
    for route in routes:
        if route.via == "served":
            continue
        assert route.via == "unit_request", route
        reached = _resolve(route.prices, deflated=deflated)
        assert reached.status == "definite", (route, reached.no_data_reason)
        assert served_prices(reached.specs[0]) == [route.prices]
        assert PriceBasisRoute(prices=route.prices, via="served") in _routes(reached)
    bases: tuple[Literal["current", "constant"], ...] = ("current", "constant")
    omitted = [prices for prices in bases if prices not in listed]
    assert omitted == ([] if deflated else ["constant"])
    for prices in omitted:
        assert _resolve(prices, deflated=deflated).status != "definite", prices


_MEASURED = "testConvertMultiExpenditure"
_PRICED_INDEX = MeasureIndex(
    axes=(
        MeasureAxis(axis="measuredProperty", kind="shape", role="basis", prefer=(_MEASURED,)),
        MeasureAxis(
            axis="measurementQualifier", kind="shape", role="free", prefer=("Nominal", "RealValue")
        ),
    ),
    values=tuple(
        MeasureValueRow(
            dcid=dcid, axis=axis, label=label, synonyms=(), short_name=None, matchable=True
        )
        for dcid, axis, label in (
            (_MEASURED, "measuredProperty", "expenditure"),
            ("Nominal", "measurementQualifier", "nominal"),
            ("RealValue", "measurementQualifier", "real terms"),
        )
    ),
    partition_labels=(
        MeasurePartitionLabel(axis_values=(("measuredProperty", _MEASURED),), label="expenditure"),
    ),
)
"""A measure index whose one measure the fixture publishes at current and constant prices."""


def _partition(qualifier: str) -> MeasurePartition:
    return MeasurePartition(
        values=(("measuredProperty", _MEASURED), ("measurementQualifier", qualifier)),
        members=(SV_A, SV_B),
    )


def test_the_unit_option_beside_a_unit_request_serves_the_basis_it_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Spec serving current prices by unit request lists constant prices by its unit
    option. Resubmitting the option's definition, as Search emits it, serves constant
    prices from the fixture's members published in real terms."""
    monkeypatch.setattr(spec_build_module, "get_measure_index", lambda: _PRICED_INDEX)
    elected = conversion_resubmit(currency="USD").inp.identity
    alternatives, _ = _measure_alternatives(
        elected, _partition("Nominal"), (_partition("RealValue"),)
    )
    assert alternatives is not None
    (option,) = alternatives
    assert option.axis == "unit"
    assert [(value.axis, value.value.ref) for value in option.measure_axis_values][-1] == (
        "measurementQualifier",
        "RealValue",
    )

    real = {"dcid": "RealValue"}
    monkeypatch.setattr(
        narrowing,
        "NODES",
        {
            dcid: (
                {**node, "arcs": {**node["arcs"], "measurementQualifier": {"nodes": [real]}}}
                if "arcs" in node
                else node
            )
            for dcid, node in narrowing.NODES.items()
        },
    )
    monkeypatch.setattr(
        narrowing,
        "CONVERTIBLE_STAT_VAR_ARCS",
        {**CONVERTIBLE_STAT_VAR_ARCS, "measurementQualifier": ("RealValue",)},
    )
    fixture = conversion_resubmit(currency="USD")
    resubmit = fixture.__class__(
        inp=ResubmitIdentityPayload(identity=option.definition.identity),
        graph=fixture.graph,
        sdmx=fixture.sdmx,
        coverage=fixture.coverage,
        options=fixture.options,
    )
    region = resubmit.resolve()

    assert region.status == "definite", region.no_data_reason
    (spec,) = region.specs
    assert spec.spec_id == option.definition.spec_id
    assert served_prices(spec) == ["constant"]
