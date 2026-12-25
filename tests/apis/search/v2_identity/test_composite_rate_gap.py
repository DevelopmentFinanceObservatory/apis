"""A composite in a currency without a rate in some year of its window. The id of a stored one
names every one of those years and its build refuses, so its description refuses too, with the
code and cause of the build, at either identity version and whichever end of the window the
rates leave out. A posted one of version 2 is refused alike. A posted `spec1` one is answered
over the years that convert, and refused where they end before its last year."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Literal
from unittest.mock import patch

import httpx
import pytest

from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    ResolveRequest,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.doors.response import DefinitePart, NoDataPart
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    RecipeTables,
    bound_conversion_catalogue,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine import app as search_app
from search.engine import core as search_core
from search.engine.entry.describe import DescribeEntry, DescribeInput, DescribeRequest
from tests.apis.search import test_composite_mint
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import MATERIALISE_BASE_URL, offline_resolve, walk_arcs
from tests.apis.search.test_promote_shape_sample import (
    HEADLINE,
    USA,
    SampleReader,
    composites,
    member_node,
)
from tests.data_tools.materialise._rate_table_support import (
    RateTableServer,
    conversion_arcs,
    recipe_table_bodies,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_DAC1 = "provenance/OECDDAC1"
_RECIPE = "ConversionRecipeDAC"
_FAMILY = f"{_DAC1}@FinancialFlow|amount|measuredValue|Nominal|"
_WINDOW = range(2015, 2021)


def _coverage(document: dict[str, Any]) -> Any:
    """The headline's series in current dollars (`test_composite_mint.headline_coverage`)."""
    dollars = FacetMetadata(provenance_id=_DAC1, observation_period="P1Y", unit="CurrencyUSD")
    build = test_composite_mint.build_coverage_index

    def in_dollars(rows: Any, **kwargs: Any) -> Any:
        return build(rows, facet_metadata={"facet": dollars}, **kwargs)

    with patch.object(test_composite_mint, "build_coverage_index", in_dollars):
        return test_composite_mint.headline_coverage(document)


def _resolved(
    monkeypatch: pytest.MonkeyPatch,
    *,
    version: Literal["spec1", 2],
    described: bool,
    currency: str,
    unrated: tuple[int, ...],
) -> Any:
    """The part of the OECD headline of `version` in current `currency`, whose rates lack the
    years `unrated`, `described` as a stored dataset or posted as an edited identity."""
    window = {"kind": "range", "start_year": _WINDOW[0], "end_year": _WINDOW[-1]}
    spec1 = composites()[HEADLINE] | {"entities": {"origin": [USA]}, "requested_window": window}
    unit = {"state": "value", "request": {"currency": currency, "prices": "current"}}
    document = spec1 | {"facets": spec1["facets"] | {"unit": unit}}
    if version == 2:
        document |= {"identity_version": 2, "family": _FAMILY}
    identity = BaseIdentity.model_validate(document)
    service = _coverage(spec1)
    monkeypatch.setattr(search_app, "get_coverage_service", lambda: service)
    monkeypatch.setattr(search_core, "get_coverage_service", lambda: service)
    graph = FakeGraph(
        nodes={
            USA: {"label": "United States", "type": "Country"},
            **{row.dcid: member_node(row) for row in get_index().statvars},
        }
    )
    rated = {"USD": frozenset(_WINDOW), currency: frozenset(_WINDOW) - set(unrated)}
    tables = RecipeTables(
        rate_years=rated, deflator_years={}, base_year_min=2015, base_year_max=2020
    )
    catalogue = ConversionCatalogue(
        recipes=MappingProxyType({_DAC1: _RECIPE}),
        tables=MappingProxyType({_RECIPE: tables}),
        national_currencies=MappingProxyType({}),
        default_base_year=2020,
    )
    rates = {f"Currency{code}": dict.fromkeys(sorted(years), 1.0) for code, years in rated.items()}
    server = RateTableServer(
        recipe_table_bodies(_RECIPE, rates=rates, deflators=None),
        fallback=lambda _request: httpx.Response(404),
    )
    arcs = conversion_arcs(recipe_id=_RECIPE, provenance_id=_DAC1, currencies=list(rates))
    request: Any
    if described:
        stored = DescribeEntry(dataset_id=identity_spec_id(identity), identity=identity)
        request = DescribeRequest(input=DescribeInput(entry=stored))
    else:
        posted = ResubmitIdentityEntry(
            variable_text="official development assistance", identity=identity
        )
        request = ResolveRequest(input=DatasetResubmitInput(entries=[posted]))
    with bound_conversion_catalogue(catalogue):
        response = offline_resolve(
            request,
            graph=graph,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=SampleReader(serve=False, arcs=walk_arcs(graph) | arcs),
            materialise_sdmx=server.client(base_url=MATERIALISE_BASE_URL),
            rate_cache=RateTableCache(),
        )

    (part,) = response.parts
    return part


_GAPS = {
    "the-years-of-one-component": ("SAR", (2018, 2019, 2020)),
    "the-last-year": ("SAR", (2020,)),
    "a-year-in-the-middle": ("SAR", (2019,)),
    "the-first-years": ("KES", (2015, 2016)),
}


@pytest.mark.parametrize(
    ("version", "described", "currency", "unrated"),
    [
        pytest.param(version, described, *gap, id=f"{name}-{door}")
        for name, gap in _GAPS.items()
        for door, version, described in (
            ("stored-spec1", "spec1", True),
            ("posted-spec1", "spec1", False),
            ("stored-version-2", 2, True),
            ("posted-version-2", 2, False),
        )
        # Answered over the years that convert, which end with its last year.
        if (name, door) != ("the-first-years", "posted-spec1")
    ],
)
def test_a_composite_whose_id_names_a_year_without_a_rate_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    version: Literal["spec1", 2],
    described: bool,
    currency: str,
    unrated: tuple[int, ...],
) -> None:
    """The OECD headline reads net flows to 2017 and grant equivalents from 2018. Without a
    rate from 2018 the years that convert hold no year of the second, and without one before
    2017 they hold years of both. A posted `spec1` one is refused only where the years that
    convert end before its last."""
    part = _resolved(
        monkeypatch, version=version, described=described, currency=currency, unrated=unrated
    )
    assert isinstance(part, NoDataPart), part
    refused = part.no_data
    assert refused.reason == "rate_coverage_gap"
    assert refused.cause is not None
    assert (refused.cause.code, refused.cause.entities) == (
        "rate_missing",
        [f"Currency{currency}@{year}" for year in unrated],
    )
    assert refused.rate_gap is not None
    assert refused.rate_gap["unrated"] == {currency: unrated}


def test_a_posted_spec1_composite_is_answered_over_the_years_that_convert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    part = _resolved(
        monkeypatch, version="spec1", described=False, currency="KES", unrated=(2015, 2016)
    )
    assert isinstance(part, DefinitePart), part
    shown = [d.shown for d in part.departures if d.code == "year_unavailable"]
    assert shown == ["2017 to 2020"]
