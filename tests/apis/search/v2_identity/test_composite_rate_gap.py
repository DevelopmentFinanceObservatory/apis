"""A composite in a currency without a rate in some year of its window. The id of a stored one
names every one of those years and its build refuses, so its description refuses too, with the
code and cause of the build, at either identity version and whichever end of the window the
rates leave out. A posted one is refused alike. A year the composite drops needs no rate: it is
in no row of the build, and the composite is answered and described without it."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Literal
from unittest.mock import patch

import httpx
import pytest

from dfo_apis.search.families.values.bound_values import served_members
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ResolveRequest,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.response import DefinitePart, NoDataPart
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    RecipeTables,
    bound_conversion_catalogue,
)
from dfo_data_tools.indexes.code_index.model.composites import component_identities
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine import app as search_app
from search.engine import core as search_core
from search.engine.entry.describe import DescribeEntry, DescribeInput, DescribeRequest
from tests.apis.search import test_composite_mint
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import MATERIALISE_BASE_URL, offline_resolve, walk_arcs
from tests.apis.search.test_promote_shape_sample import (
    _CRS_INCLUSIVE,
    _KEN,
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
_WINDOW = range(2015, 2021)
_CRS_WINDOW = range(2019, 2022)
_ROLES = RoleNames(donor="financingProvider", recipient="financingRecipient")


def _family(document: dict[str, Any]) -> str:
    """The version 2 family of `document`'s table."""
    shape = document["shape"]
    source = next(
        c.recipe.dataset
        for c in component_identities(get_index(), document) or ()
        if c.role != "imputed"
    )
    axes = ("population_type", "measured_property", "stat_type", "measurement_qualifier")
    return f"{source}@{'|'.join(shape.get(axis) or '' for axis in axes)}|"


def _coverage(document: dict[str, Any]) -> Any:
    """The headline's series in current dollars (`test_composite_mint.headline_coverage`)."""
    dollars = FacetMetadata(provenance_id=_DAC1, observation_period="P1Y", unit="CurrencyUSD")
    build = test_composite_mint.build_coverage_index

    def in_dollars(rows: Any, **kwargs: Any) -> Any:
        return build(rows, facet_metadata={"facet": dollars}, **kwargs)

    with patch.object(test_composite_mint, "build_coverage_index", in_dollars):
        return test_composite_mint.headline_coverage(document)


def _crs_coverage(document: dict[str, Any]) -> FakeCoverageService:
    """The CRS table's series from the United States to Kenya in 2019 to 2021, and the imputed
    table's in 2020 and 2021 alone, in current dollars."""
    rows = []
    facets = {}
    for component in component_identities(get_index(), document) or ():
        source = component.recipe.dataset
        years = list(_CRS_WINDOW if component.role == "bilateral" else _CRS_WINDOW[1:])
        facets[source] = FacetMetadata(
            provenance_id=source, observation_period="P1Y", unit="CurrencyUSD"
        )
        members = served_members(BaseIdentity.model_validate(component.identity)) or ()
        rows += [(dcid, source, USA, _KEN, years) for dcid in members]
    return FakeCoverageService(
        build_coverage_index(
            rows, facet_metadata=facets, role_names={dcid: _ROLES for dcid, *_ in rows}
        )
    )


def _resolved(
    monkeypatch: pytest.MonkeyPatch,
    *,
    version: Literal["spec1", 2],
    described: bool,
    currency: str,
    unrated: tuple[int, ...],
    composite: str = HEADLINE,
) -> Any:
    """The part of `composite` of `version` in current `currency`, whose rates lack the years
    `unrated`, `described` as a stored dataset or posted as an edited identity."""
    headline = composite == HEADLINE
    years = _WINDOW if headline else _CRS_WINDOW
    window = {"kind": "range", "start_year": years[0], "end_year": years[-1]}
    entities = {"origin": [USA]} | ({} if headline else {"destination": [_KEN]})
    spec1 = composites()[composite] | {"entities": entities, "requested_window": window}
    unit = {"state": "value", "request": {"currency": currency, "prices": "current"}}
    document = spec1 | {"facets": spec1["facets"] | {"unit": unit}}
    if version == 2:
        document |= {"identity_version": 2, "family": _family(spec1)}
    identity = BaseIdentity.model_validate(document)
    service = _coverage(spec1) if headline else _crs_coverage(spec1)
    rated = {"USD": frozenset(years), currency: frozenset(years) - set(unrated)}
    return answered(
        monkeypatch, identity, identity_version=2, service=service, rated=rated, described=described
    )


def answered(
    monkeypatch: pytest.MonkeyPatch,
    identity: BaseIdentity,
    *,
    identity_version: Literal["spec1", 2],
    service: FakeCoverageService,
    rated: dict[str, frozenset[int]],
    described: bool,
) -> Any:
    """The part `identity` answers over the series of `service`, with exchange rates in the
    years of `rated` alone, by currency."""
    years = sorted(frozenset().union(*rated.values()))
    monkeypatch.setattr(search_app, "get_coverage_service", lambda: service)
    monkeypatch.setattr(search_core, "get_coverage_service", lambda: service)
    graph = FakeGraph(
        nodes={
            USA: {"label": "United States", "type": "Country"},
            _KEN: {"label": "Kenya", "type": "Country"},
            "country/FRA": {"label": "France", "type": "Country"},
            **{row.dcid: member_node(row) for row in get_index().statvars},
        }
    )
    tables = RecipeTables(
        rate_years=rated, deflator_years={}, base_year_min=years[0], base_year_max=years[-1]
    )
    sources = {
        c.recipe.dataset
        for c in component_identities(
            get_index(), identity.model_dump(mode="json", exclude_none=True)
        )
        or ()
    }
    catalogue = ConversionCatalogue(
        recipes=MappingProxyType(dict.fromkeys(sources, _RECIPE)),
        tables=MappingProxyType({_RECIPE: tables}),
        national_currencies=MappingProxyType({}),
        default_base_year=2020,
    )
    rates = {f"Currency{code}": dict.fromkeys(sorted(held), 1.0) for code, held in rated.items()}
    server = RateTableServer(
        recipe_table_bodies(_RECIPE, rates=rates, deflators=None),
        fallback=lambda _request: httpx.Response(404),
    )
    arcs: dict[str, Any] = {}
    for source in sources:
        arcs |= conversion_arcs(recipe_id=_RECIPE, provenance_id=source, currencies=list(rates))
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
            identity_version=identity_version,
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
    ],
)
def test_a_composite_whose_id_names_a_year_without_a_rate_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    version: Literal["spec1", 2],
    described: bool,
    currency: str,
    unrated: tuple[int, ...],
) -> None:
    """The OECD headline reads net flows to 2017 and grant equivalents from 2018, so it serves
    every year of its window and needs a rate in each."""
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


@pytest.mark.parametrize(
    ("unrated", "served"),
    [((2019,), True), ((2020,), False), ((2021,), False)],
    ids=["dropped-year", "first-served-year", "last-year"],
)
@pytest.mark.parametrize(
    ("version", "described"),
    [("spec1", True), ("spec1", False), (2, True), (2, False)],
    ids=["stored-spec1", "posted-spec1", "stored-version-2", "posted-version-2"],
)
def test_a_composite_needs_a_rate_only_in_the_years_it_serves(
    monkeypatch: pytest.MonkeyPatch,
    version: Literal["spec1", 2],
    described: bool,
    unrated: tuple[int, ...],
    served: bool,
) -> None:
    """The CRS table has 2019 and the imputed one does not, so the composite serves 2020 and
    2021. `test_mint_composite` pins the build's verdict on the same rows and rates."""
    part = _resolved(
        monkeypatch,
        version=version,
        described=described,
        currency="SAR",
        unrated=unrated,
        composite=_CRS_INCLUSIVE,
    )
    if served:
        assert isinstance(part, DefinitePart), part
        headline = part.spec.resolved.headline
        assert headline is not None
        assert [year.year for year in headline.recent_years or []] == [2021, 2020]
        return
    assert isinstance(part, NoDataPart), part
    assert part.no_data.rate_gap is not None
    assert part.no_data.rate_gap["unrated"] == {"SAR": unrated}
