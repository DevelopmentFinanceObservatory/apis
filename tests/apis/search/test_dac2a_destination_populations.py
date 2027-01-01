"""A DAC2a composite that counts bilateral flows reads bilateral-side destinations alone. Aid type
206 has rows for each agency and a `DACAllRecipients` row spanning both sides, so an open
destination reading every row would count core contributions.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import httpx
import pytest

from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveOptions,
    ResolveRequest,
    WholeRequest,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    NoDataPart,
    Resolution,
)
from dfo_apis.search.models.spec.scope import (
    ChoiceOrigin,
    Entry,
    OptionAvailability,
    PartScope,
)
from dfo_apis.search.models.spec.spec import (
    Relaxation,
    Spec,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
)
from dfo_apis.search.reading.matches.quantity import NamedDenominator
from dfo_apis.search.render.heading import LATEST_YEAR_LABEL
from dfo_apis.search.render.plan import render_sentence_plan
from dfo_apis.search.retrieval.materialise import role_resolve
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    RecipeTables,
    bound_conversion_catalogue,
)
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_apis.search.scope import composite as scope_composite
from dfo_apis.search.scope.axes import provider, provider_options
from dfo_apis.search.scope.compile import Refusal
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.datacommons.graph import errors
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.code_index.model.composites import (
    CompositeNotServable,
    destination_population,
)
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A_INCLUSIVE
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine.entry.describe import DescribeRequest
from search.engine.region import (
    candidates,
    definition_materialise,
    phase_answer,
    phase_place_materialise,
    pipeline,
    scope_decision,
)
from search.engine.region.result import (
    RegionResult,
)
from search.engine.region.state import ResolveState
from search.scope.whole import WholeRefusal
from tests.apis.search.scope.test_whole import assert_the_part_is_withdrawn_under_each_id_it_has
from tests.apis.search.support._described import describe_request, edited_scope
from tests.apis.search.support._fake_coverage import FakeCoverageService, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    MATERIALISE_BASE_URL,
    ObsFacetFixture,
    build_materialise_double,
    offline_resolve,
    walk_arcs,
)
from tests.apis.search.test_aid_dataset_bind_e2e import ScriptedLLM, arcs
from tests.apis.search.test_promote_shape_sample import SampleReader
from tests.apis.search.test_whole_total_bind_e2e import (
    ALL_RECIPIENTS,
    DAC2A,
    DAC2A_ATTRIBUTED,
    DAC2A_MEMBER,
    DEU,
    ETH,
    FRA,
    VARIABLE,
    whole_total_graph,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue, provenance_row
from tests.data_tools.materialise._rate_table_support import (
    RateTableServer,
    conversion_arcs,
    recipe_table_bodies,
)
from tests.data_tools.materialise.conftest import FakeGraphReader

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
)


BILATERAL = "provenance/ONEDAC2aBilateral"
AGENCY = "EuropeanCommission"
KEN = "country/KEN"
_OFFICIAL = "DACOfficialDonors"
YEARS = (2019, 2020, 2021)
NAMES = RoleNames(donor="financingProvider", recipient="financingRecipient")
# What each (stat var, donor, recipient) has in every year.
HELD = {
    (DAC2A_MEMBER, FRA, ETH): 100,
    (DAC2A_MEMBER, FRA, AGENCY): 200,
    (DAC2A_MEMBER, FRA, ALL_RECIPIENTS): 500,
    (DAC2A_ATTRIBUTED, FRA, ETH): 7,
    (DAC2A_MEMBER, _OFFICIAL, ETH): 900,
    (DAC2A_MEMBER, _OFFICIAL, AGENCY): 300,
    # Germany's total ODA went to the agency alone.
    (DAC2A_MEMBER, DEU, AGENCY): 400,
}
SPURIOUS = {AGENCY, ALL_RECIPIENTS}


# The imputed line has a recipient France's total ODA has no row to.
IMPUTED_ONLY = {**HELD, (DAC2A_ATTRIBUTED, FRA, KEN): 11}

# The bilateral population's total (`RolePopulation.total`).
DEVELOPING = "DACDevelopingCountries"
# The population's total in place of the total spanning both sides.
AT_TOTAL = {
    **{key: value for key, value in HELD.items() if key[2] != ALL_RECIPIENTS},
    (DAC2A_MEMBER, FRA, DEVELOPING): 150,
}
# The top donors are counted on DAC2a's net convention (`phase_election._part_basis`), so the
# ranking reads the net member.
_DAC2A_NET = "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal"
AT_TOTAL_NET = {
    **AT_TOTAL,
    **{(_DAC2A_NET, donor, to): v for (sv, donor, to), v in AT_TOTAL.items() if sv == DAC2A_MEMBER},
}


@pytest.fixture
def _coverage(monkeypatch: pytest.MonkeyPatch) -> CoverageIndex:
    return patched_coverage(monkeypatch, HELD)


def patched_coverage(
    monkeypatch: pytest.MonkeyPatch, held: dict[tuple[str, str, str], int], *, unit: str = "USD"
) -> CoverageIndex:
    return patch_coverage(
        monkeypatch,
        [(sv, "dac2a", donor, recipient, list(YEARS)) for (sv, donor, recipient) in held],
        role_names=dict.fromkeys(
            (DAC2A_MEMBER, _DAC2A_NET, DAC2A_ATTRIBUTED, *(sv for sv, _, _ in held)), NAMES
        ),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=DAC2A, unit=unit)},
    )


def graph_with_parties():
    graph = whole_total_graph(variable=VARIABLE, members=(DAC2A_MEMBER, DAC2A_ATTRIBUTED))
    population = destination_population(get_index(), DAC2A)
    parties = (*population.members, population.total, AGENCY, ALL_RECIPIENTS)
    for dcid in parties:
        graph._nodes.setdefault(dcid, {"label": dcid, "type": "Organization"})
    graph._nodes[_DAC2A_NET] = {
        "label": _DAC2A_NET,
        "type": "StatisticalVariable",
        "arcs": arcs(_DAC2A_NET),
    }
    return graph


def fake_sdmx(held: dict[tuple[str, str, str], int] = HELD, *, unit: str = "USD") -> FakeSdmxClient:
    observations: dict[str, dict] = {}
    for (sv, donor, recipient), value in held.items():
        facet = Facet(
            earliest_date=str(YEARS[0]),
            latest_date=str(YEARS[-1]),
            obs_count=len(YEARS),
            dates=tuple(str(y) for y in YEARS),
            values=(float(value),) * len(YEARS),
            provenance_id=DAC2A,
            unit=unit,
            facet_id="dac2a",
        )
        key = (("financingProvider", donor), ("financingRecipient", recipient))
        observations.setdefault(sv, {})[key] = [facet]
    return FakeSdmxClient(observations=observations, availability={})


def materialise() -> tuple[FakeGraphReader, MaterialiseSdmxClient]:
    graph, sdmx, _requests = build_materialise_double(
        {
            (sv, (("financingProvider", donor), ("financingRecipient", recipient))): [
                ObsFacetFixture(
                    facet_id="dac2a",
                    points=tuple((str(year), float(value)) for year in YEARS),
                    provenance_id=DAC2A,
                    unit="USD",
                )
            ]
            for (sv, donor, recipient), value in HELD.items()
        }
    )
    return graph, sdmx


def base_identity(provenance: str) -> BaseIdentity:
    return BaseIdentity.model_validate(
        {
            "identity_version": "spec1",
            "shape": {
                "kind": "statvar_schema",
                "population_type": "FinancialFlow",
                "measured_property": "amount",
                "stat_type": "measuredValue",
                "measurement_qualifier": "Nominal",
            },
            "slots": [
                {"property": "dac2aAidType", "binding": ref("DAC2aAidType206")},
                {"property": "financialFlowType", "binding": ref("Disbursement")},
                {"property": "nettingBasis", "binding": ref("Gross")},
            ],
            "entities": {"origin": [FRA]},
            "open_roles": ["destination"],
            "requested_window": {"kind": "range", "start_year": 2019, "end_year": 2021},
            "facets": {"provenance": ref(provenance)},
        }
    )


def ref(ref: str) -> dict[str, str]:
    return {"state": "value", "ref": ref}


def definition_request(identity: BaseIdentity, *, observations: bool = False) -> DescribeRequest:
    return describe_request(identity, ResolveOptions(include_observations=observations))


@dataclass(frozen=True)
class TableRead:
    """One read of a part's table. A nearest-real read names its places as subjects, so its
    recipients are None.
    """

    step: str
    within: bool
    recipients: tuple[str, ...] | None


# The nearest-real query reads through `graph_confirm_resolve` by its module attribute, which no
# other step does.
_READ_SITES = {
    "answer": (phase_place_materialise, "run_materialise"),
    "resubmit": (definition_materialise, "run_materialise"),
    "candidate": (candidates, "materialise"),
    "nearest-real": (role_resolve, "graph_confirm_resolve"),
}


def table_reads(monkeypatch: pytest.MonkeyPatch) -> list[TableRead]:
    """Every read of a part's table from here on."""
    reads: list[TableRead] = []

    def counting(step: str, read: Callable[..., Any]) -> Callable[..., Any]:
        def counted(*args: Any, within: Any, **kwargs: Any) -> Any:
            # The nearest-real read names its places as subject dcids; every other takes role-keyed
            # entities third.
            recipients = (
                None if step == "nearest-real" else tuple(args[2].get("financingRecipient", ()))
            )
            reads.append(TableRead(step, bool(within), recipients))
            return read(*args, within=within, **kwargs)

        return counted

    for step, (module, name) in _READ_SITES.items():
        monkeypatch.setattr(module, name, counting(step, getattr(module, name)))
    return reads


def counted(reads: list[TableRead]) -> list[tuple[str, bool]]:
    return [(read.step, read.within) for read in reads]


def definite_part(response: Any) -> DefinitePart:
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


def ended_state(
    monkeypatch: pytest.MonkeyPatch, scenario: str, *, sdmx: FakeSdmxClient | None = None
) -> ResolveState:
    """The state a fresh answer of `scenario` ends its pass with."""
    captured: list[ResolveState] = []
    preview = pipeline._with_composite_preview

    async def capture(result: RegionResult, state: ResolveState) -> RegionResult:
        captured.append(state)
        return await preview(result, state)

    monkeypatch.setattr(pipeline, "_with_composite_preview", capture)
    offline_resolve(
        SCENARIOS[scenario](),
        graph=graph_with_parties(),
        llm=ScriptedLLM(VARIABLE),
        sdmx=fake_sdmx() if sdmx is None else sdmx,
    )
    (state,) = captured
    return state


def resolve_resubmit(
    identity: BaseIdentity,
    *,
    identity_version: IdentityVersion = "spec1",
    held: dict[tuple[str, str, str], int] = HELD,
) -> DefinitePart:
    return definite_part(
        offline_resolve(
            definition_request(identity),
            identity_version=identity_version,
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(held),
        )
    )


@pytest.mark.parametrize(
    ("provenance", "series"),
    [
        pytest.param(BILATERAL, 1, id="bilateral"),
        pytest.param(DAC2A_INCLUSIVE, 2, id="inclusive"),
    ],
)
def test_a_resubmit_counts_no_agency_or_spanning_series_for_an_open_destination(
    provenance: str, series: int
) -> None:
    spec = resolve_resubmit(base_identity(provenance)).spec

    headline = spec.resolved.headline
    assert headline is not None
    assert headline.role_counts["financingRecipient"] == 1
    assert headline.series == series


def _preview(identity: BaseIdentity) -> list[tuple[str, str, float]]:
    materialise_graph, materialise_sdmx = materialise()
    response = offline_resolve(
        definition_request(identity, observations=True),
        graph=graph_with_parties(),
        llm=ScriptedLLM(VARIABLE),
        sdmx=fake_sdmx(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
    )
    assert isinstance(response, Resolution)
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    observations = part.spec.resolved.observations
    assert observations is not None
    read: list[tuple[str, str, float]] = []
    for series in observations.series:
        value = next(p.value for p in series.points if p.date == "2021")
        assert value is not None
        destination = next(e.ref for e in series.entities if e.role == "destination")
        read.append((series.stat_var.ref, destination, value))
    return read


@pytest.mark.parametrize(
    ("provenance", "total"),
    [
        pytest.param(BILATERAL, 100.0, id="bilateral"),
        pytest.param(DAC2A_INCLUSIVE, 100.0 + 7.0, id="inclusive"),
    ],
)
def test_a_composite_preview_holds_the_country_row_and_inclusive_adds_106(
    provenance: str, total: float
) -> None:
    read = _preview(base_identity(provenance))

    assert {destination for _sv, destination, _value in read} == {ETH}
    assert sum(value for _sv, _destination, value in read) == total


def fresh_request(
    entities: list[tuple[str, str]],
    *,
    message: str,
    open_role: str | None,
    time_text: str = "2019-2021",
) -> ResolveRequest:
    return ResolveRequest(
        input=ParsedInput(
            parts=[
                ParsedPart(
                    variable_text=VARIABLE,
                    entities=[ParsedEntity(text=text, role_text=role) for role, text in entities],
                    open_roles=[open_role] if open_role else [],
                    time_text=time_text,
                )
            ],
            user_message=message,
        )
    )


FRANCE = ("from", "France")
# H1 to H6 of the headline set that read DAC2a.
SCENARIOS: dict[str, Callable[[], ResolveRequest]] = {
    "H1": lambda: fresh_request(
        [FRANCE], message="official development assistance from France", open_role="recipient"
    ),
    "H2": lambda: fresh_request(
        [FRANCE],
        message="official development assistance from France including imputed multilateral",
        open_role="recipient",
    ),
    "H5": lambda: fresh_request(
        [FRANCE, ("to", "all recipients")],
        message="official development assistance from France to all recipients",
        open_role=None,
    ),
    "H6": lambda: fresh_request(
        [("from", "All Donors, Total")],
        message="official development assistance from all donors",
        open_role="recipient",
    ),
    "H1-latest": lambda: fresh_request(
        [FRANCE],
        message="official development assistance from France",
        open_role="recipient",
        time_text="latest",
    ),
    "H2-latest": lambda: fresh_request(
        [FRANCE],
        message="official development assistance from France including imputed multilateral",
        open_role="recipient",
        time_text="latest",
    ),
    "D2": lambda: fresh_request(
        [FRANCE], message="official development assistance from France", open_role=None
    ),
    "D2-ranking": lambda: fresh_request(
        [], message="top donors of official development assistance", open_role="donor"
    ),
}


def answer(
    spec: Spec, part: DefinitePart, *, words: frozenset[str] = frozenset()
) -> dict[str, Any]:
    """`words` are warning codes the request's words raise, which a resubmit does not."""
    resolved = spec.resolved
    dump = lambda model: None if model is None else model.model_dump(mode="json")  # noqa: E731
    return {
        "scope": dump(resolved.scope),
        "headline": dump(resolved.headline),
        "coverage": dump(resolved.coverage),
        "entities": [dump(entity) for entity in resolved.entities],
        "warnings": sorted((w.code, w.message) for w in part.warnings if w.code not in words),
    }


def resolve_fresh(scenario: str, *, held: dict[tuple[str, str, str], int] = HELD) -> DefinitePart:
    return definite_part(
        offline_resolve(
            SCENARIOS[scenario](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(held),
        )
    )


@pytest.mark.parametrize(
    ("scenario", "held"),
    [
        *((scenario, HELD) for scenario in ("H1", "H2", "H5", "H6")),
        pytest.param("D2", AT_TOTAL, id="D2"),
        pytest.param("D2-ranking", AT_TOTAL_NET, id="D2-ranking"),
    ],
)
def test_a_fresh_answer_equals_a_resubmit_of_its_definition(
    scenario: str, held: dict[tuple[str, str, str], int], monkeypatch: pytest.MonkeyPatch
) -> None:
    patched_coverage(monkeypatch, held)
    fresh = resolve_fresh(scenario, held=held)

    again = resolve_resubmit(fresh.spec.definition.identity, held=held)

    assert again.spec.spec_id == fresh.spec.spec_id
    assert answer(again.spec, again) == answer(fresh.spec, fresh)


def conversion_doubles(
    graph: Any, *, rate_years: dict[str, set[int]], deflator_years: dict[str, set[int]]
) -> tuple[ConversionCatalogue, dict[str, Any]]:
    """Each currency has a rate in `rate_years` and each provider a deflator in `deflator_years`."""
    recipe = "ConversionRecipeDAC"
    held = frozenset[int]().union(*deflator_years.values())
    catalogue = ConversionCatalogue(
        recipes=MappingProxyType(dict.fromkeys((DAC2A, BILATERAL, DAC2A_INCLUSIVE), recipe)),
        tables=MappingProxyType(
            {
                recipe: RecipeTables(
                    rate_years={code: frozenset(years) for code, years in rate_years.items()},
                    deflator_years={
                        dcid: frozenset(years) for dcid, years in deflator_years.items()
                    },
                    base_year_min=min(held),
                    base_year_max=max(held),
                )
            }
        ),
        national_currencies=MappingProxyType({}),
        default_base_year=2021,
        entity_names=MappingProxyType({dcid: dcid for dcid in deflator_years}),
    )
    currencies = {f"Currency{code}": sorted(years) for code, years in rate_years.items()}
    server = RateTableServer(
        recipe_table_bodies(
            recipe,
            rates={dcid: dict.fromkeys(years, 1.0) for dcid, years in currencies.items()},
            deflators={
                dcid: dict.fromkeys(sorted(years), 100.0) for dcid, years in deflator_years.items()
            },
        ),
        fallback=lambda _request: httpx.Response(404),
    )
    rate_arcs: dict[str, Any] = {}
    for source in catalogue.recipes:
        rate_arcs |= conversion_arcs(
            recipe_id=recipe, provenance_id=source, currencies=list(currencies)
        )
    return catalogue, {
        "materialise_graph": SampleReader(serve=False, arcs=walk_arcs(graph) | rate_arcs),
        "materialise_sdmx": server.client(base_url=MATERIALISE_BASE_URL),
        "rate_cache": RateTableCache(),
    }


def in_unit(request: ResolveRequest, unit_text: str) -> ResolveRequest:
    (part,) = request.input.parts
    asked = part.model_copy(update={"unit_text": unit_text})
    return request.model_copy(update={"input": request.input.model_copy(update={"parts": [asked]})})


def _converted(
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    *,
    identity_version: IdentityVersion = "spec1",
    unit_text: str,
    rate_years: dict[str, set[int]],
    deflator_years: set[int],
) -> tuple[DefinitePart, DefinitePart]:
    """The answer in `unit_text`, and its definition posted back."""
    patched_coverage(monkeypatch, HELD, unit="CurrencyUSD")
    graph = graph_with_parties()
    catalogue, clients = conversion_doubles(
        graph, rate_years=rate_years, deflator_years={FRA: deflator_years}
    )

    def answered(request: ResolveRequest | DescribeRequest) -> DefinitePart:
        return definite_part(
            offline_resolve(
                request,
                identity_version=identity_version,
                graph=graph,
                llm=ScriptedLLM(VARIABLE),
                sdmx=fake_sdmx(unit="CurrencyUSD"),
                **clients,
            )
        )

    with bound_conversion_catalogue(catalogue):
        fresh = answered(in_unit(SCENARIOS[scenario](), unit_text))
        again = answered(definition_request(fresh.spec.definition.identity))
    return fresh, again


@pytest.mark.parametrize(
    ("scenario", "provenance", "roles"),
    [
        pytest.param("H1", BILATERAL, ["bilateral"], id="bilateral"),
        pytest.param("H2", DAC2A_INCLUSIVE, ["bilateral", "imputed"], id="inclusive"),
    ],
)
def test_constant_prices_keep_the_years_beside_a_deflator_gap_at_every_door(
    scenario: str, provenance: str, roles: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """France's deflators lack 2020 alone, and every door counts the same years."""
    years = set(range(2015, 2025))
    fresh, again = _converted(
        monkeypatch,
        scenario,
        unit_text="constant 2021 US dollars",
        rate_years={"USD": years},
        deflator_years=years - {2020},
    )

    for answered in (fresh, again):
        resolved = answered.spec.resolved
        assert answered.spec.definition.identity.requested_window.model_dump(
            mode="json", exclude_none=True
        ) == {"kind": "range", "start_year": 2019, "end_year": 2021}
        assert [year.year for year in resolved.headline.recent_years] == [2021, 2019]
        assert resolved.download.window.model_dump(exclude_none=True) == {
            "start_year": 2019,
            "end_year": 2021,
        }
        assert resolved.facets["provenance"].ref == provenance
        assert [c.role for c in resolved.scope_choices.compiled.components] == roles
        assert "stated_choice_not_applied" not in {w.code for w in answered.warnings}
        for component in resolved.scope_choices.compiled.components:
            assert [tuple(span) for span in component.periods] == [(2019, 2019), (2021, 2021)]
    assert shared_fields(again)["download"] == shared_fields(fresh)["download"]
    left_out = [
        [d.model_dump(mode="json") for d in answered.departures if d.code == "year_unavailable"]
        for answered in (fresh, again)
    ]
    assert left_out[0] == left_out[1]
    assert len(left_out[0]) == 1


def test_a_plain_dataset_keeps_the_years_beside_a_deflator_gap_at_every_door(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    years = set(range(2015, 2025))
    fresh, again = _converted(
        monkeypatch,
        "H5",
        unit_text="constant 2021 US dollars",
        rate_years={"USD": years},
        deflator_years=years - {2020},
    )

    left_out = []
    for answered in (fresh, again):
        resolved = answered.spec.resolved
        assert (resolved.facets["provenance"].ref, resolved.download.rows) == (DAC2A, 2)
        assert resolved.download.window.model_dump(exclude_none=True) == {
            "start_year": 2019,
            "end_year": 2021,
        }
        left_out.append(
            [d.model_dump(mode="json") for d in answered.departures if d.code == "year_unavailable"]
        )
    assert again.spec.spec_id == fresh.spec.spec_id
    assert left_out[0] == left_out[1]
    assert len(left_out[0]) == 1


@pytest.mark.parametrize("scenario", ["H1-latest", "H2-latest"])
def test_the_latest_year_converts_though_an_older_year_has_no_rate(
    scenario: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    years = set(range(2015, 2025))
    fresh, again = _converted(
        monkeypatch,
        scenario,
        unit_text="euros",
        rate_years={"USD": years, "EUR": years - {2019}},
        deflator_years=years,
    )

    for answered in (fresh, again):
        assert answered.spec.resolved.headline.year == YEARS[-1]
        assert "unit" in answered.spec.definition.identity.facets
    assert again.spec.spec_id == fresh.spec.spec_id
    assert shared_fields(again)["download"] == shared_fields(fresh)["download"]


def shared_fields(part: DefinitePart) -> dict[str, Any]:
    """What a fresh part and a resubmit of its definition must both state."""
    spec = part.spec
    resolved = spec.resolved
    dump = lambda model: None if model is None else model.model_dump(mode="json")  # noqa: E731
    return {
        "spec_id": spec.spec_id,
        "definition": dump(spec.definition),
        "scope": dump(resolved.scope),
        "entities": [dump(entity) for entity in resolved.entities],
        "headline": dump(resolved.headline),
        "coverage": dump(resolved.coverage),
        "stat_vars": dump(resolved.stat_vars),
        "measure_label": resolved.measure_label,
        "provenance": dump(resolved.facets.get("provenance")),
        "data_years": resolved.data_years,
        "download": dump(resolved.download),
        "warnings": [dump(warning) for warning in part.warnings],
        "departures": [
            {key: value for key, value in dump(departure).items() if key not in ("asked", "text")}
            for departure in part.departures
        ],
    }


# A fresh `latest` request names no year, and a resubmit posts the year elected.
_DOOR_FACTS = ("named_window", "year_named")


@pytest.mark.parametrize("scenario", ["H1", "H2", "H6", "H5", "H1-latest"])
def test_a_fresh_composite_answer_reads_every_field_a_resubmit_reads(
    scenario: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fields the two doors state differently for the plain table too are left out: those the
    request's words decide, and those each door builds from its read.
    """
    fresh = definite_part(
        offline_resolve(
            SCENARIOS[scenario](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )
    )

    again = resolve_resubmit(fresh.spec.definition.identity)

    shared, resubmitted = shared_fields(fresh), shared_fields(again)
    if scenario == "H1-latest":
        named = {
            door: {key: shared["headline"].pop(key) for key in _DOOR_FACTS}
            for door, shared in (("fresh", shared), ("resubmit", resubmitted))
        }
        year = fresh.spec.definition.identity.requested_window.end_year
        assert named == {
            "fresh": {"named_window": None, "year_named": False},
            "resubmit": {
                "named_window": {"start_year": year, "end_year": year},
                "year_named": True,
            },
        }
        assert fresh.spec.resolved.trace.requested_window == "latest"
        # The fresh byline states the latest-year label, which the resubmit's lacks (apis#312).
        assert any(token.text == LATEST_YEAR_LABEL for token in render_sentence_plan(fresh.spec))
    assert resubmitted == shared


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="DevelopmentFinanceObservatory/apis#312: a composite identity keeps no latest window",
)
def test_a_latest_composite_answer_states_its_label_at_both_doors() -> None:
    """The composite's identity has the elected year, since the Datasets mint refuses a `latest`
    window, so only the fresh trace says latest was asked for (`heading._asks_latest`).
    """
    fresh = definite_part(
        offline_resolve(
            SCENARIOS["H1-latest"](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )
    )
    again = resolve_resubmit(fresh.spec.definition.identity)

    labelled = {
        door: any(token.text == LATEST_YEAR_LABEL for token in render_sentence_plan(spec))
        for door, spec in (("fresh", fresh.spec), ("resubmit", again.spec))
    }
    assert labelled == {"fresh": True, "resubmit": True}


@pytest.mark.parametrize(
    ("scenario", "source"),
    [
        pytest.param("H1", BILATERAL, id="H1"),
        pytest.param("H2", DAC2A_INCLUSIVE, id="H2"),
        # All recipients spans both sides, so the default reads total ODA.
        pytest.param("H5", None, id="H5"),
        # A ranking over every donor has no provider axis and still reads the composite.
        pytest.param("H6", BILATERAL, id="H6"),
    ],
)
def test_a_fresh_dac2a_answer_reads_the_composite_its_destinations_allow(
    scenario: str, source: str | None
) -> None:
    part = definite_part(
        offline_resolve(
            SCENARIOS[scenario](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )
    )

    pin = (part.spec.definition.identity.facets or {}).get("provenance")
    assert (pin.ref if isinstance(pin, IdentityBindingValue) else None) == source


def test_a_total_read_as_the_bilateral_composite_keeps_its_table_s_origin_and_source(
    bind_catalogue: Callable[[FakeCatalogue], None],
) -> None:
    bind_catalogue(FakeCatalogue(provenances={DAC2A: provenance_row(DAC2A, DFO)}))

    def answer(scenario: str) -> DefinitePart:
        return definite_part(
            offline_resolve(
                SCENARIOS[scenario](),
                graph=graph_with_parties(),
                llm=ScriptedLLM(VARIABLE),
                sdmx=fake_sdmx(),
            )
        )

    plain = answer("H5").spec.resolved.facets["provenance"]
    fresh = answer("H1")
    resubmitted = resolve_resubmit(fresh.spec.definition.identity)

    assert plain.ref == DAC2A
    assert plain.data_commons is not None
    assert plain.source is not None
    for part in (fresh, resubmitted):
        facet = part.spec.resolved.facets["provenance"]
        assert facet.ref == BILATERAL
        assert (facet.data_commons, facet.source) == (plain.data_commons, plain.source)


@pytest.mark.parametrize("scenario", ["H1", "H2"])
def test_a_fresh_bilateral_reading_lists_no_agency_in_its_scope(scenario: str) -> None:
    part = definite_part(
        offline_resolve(
            SCENARIOS[scenario](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )
    )

    scope = part.spec.resolved.scope
    assert scope is not None
    assert not {member.ref for member in scope.members} & SPURIOUS


def test_a_composite_whose_population_holds_no_row_answers_no_data_with_the_request_s_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The decision is made to elect a composite with no row, as a snapshot the read disagrees with
    would. It must not fall back to the whole table's read.
    """
    offer_the_bilateral_composite(monkeypatch)
    request = fresh_request(
        [("from", "Germany")],
        message="official development assistance from Germany",
        open_role="recipient",
    )

    response = offline_resolve(
        request, graph=graph_with_parties(), llm=ScriptedLLM(VARIABLE), sdmx=fake_sdmx()
    )

    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, NoDataPart), part
    assert part.variable_text == VARIABLE
    assert part.no_data.reason == "no_observations"


@pytest.mark.parametrize(
    ("scenario", "within"),
    [
        pytest.param("H1", True, id="within-the-population"),
        # The control.
        pytest.param("H5", False, id="whole-table"),
    ],
)
@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            errors.GraphDeadlineExceededError("deadline"),
            id="deadline",
        ),
        pytest.param(errors.GraphReadError("lost"), id="lost-read"),
    ],
)
def test_a_read_within_the_population_that_raises_is_handled_as_any_table_read(
    scenario: str, within: bool, error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_within: list[bool] = []

    def raising(*_args: Any, within: Any, **_kwargs: Any) -> Any:
        read_within.append(bool(within))
        raise error

    monkeypatch.setattr(phase_place_materialise, "run_materialise", raising)

    with pytest.raises(type(error)):
        offline_resolve(
            SCENARIOS[scenario](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )

    assert read_within == [within]


def test_a_composite_answer_keeps_the_warnings_raised_before_its_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A warning raised before the read stays on the answer read again; the whole-table read's role
    scope does not.
    """
    words = Warning(code="query_qualifier_dropped", severity="info", message="the words")
    run_materialise_task = phase_place_materialise._run_materialise_task

    async def raising_first(state: Any) -> Any:
        state.warnings.append(words)
        return await run_materialise_task(state)

    monkeypatch.setattr(phase_place_materialise, "_run_materialise_task", raising_first)

    part = definite_part(
        offline_resolve(
            SCENARIOS["H1"](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )
    )

    assert sorted((w.code, w.message) for w in part.warnings) == [
        ("query_qualifier_dropped", "the words"),
        (
            "role_scope_defaulted",
            "No recipient was named, so the answer covers the one recipient with data from France.",
        ),
    ]


def offer_the_bilateral_composite(monkeypatch: pytest.MonkeyPatch) -> None:
    """As a snapshot the read disagrees with would."""
    bilateral_option = provider_options.bilateral_option

    def available(*args: Any) -> Any:
        option = bilateral_option(*args)
        return option.model_copy(update={"availability": OptionAvailability(status="available")})

    monkeypatch.setattr(provider, "bilateral_option", available)


def test_a_composite_answer_keeps_a_denominator_its_words_name_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No row decides `denominator_unverified`, so it must survive the read within the population.
    The words are named at that check, so no earlier quantity gate reads them.
    """
    note = phase_place_materialise.note_denominator_unverified

    def naming_a_base(state: Any, shape: Any, *, spec_id: str | None) -> None:
        state.named_denominator = NamedDenominator(ref=None, base_words="people")
        note(state, shape, spec_id=spec_id)

    monkeypatch.setattr(phase_answer, "note_denominator_unverified", naming_a_base)
    monkeypatch.setattr(phase_place_materialise, "check_denominator", lambda *_: "unverified")

    part = definite_part(
        offline_resolve(
            SCENARIOS["H1"](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )
    )

    assert (part.spec.definition.identity.facets or {}).get("provenance") == (
        IdentityBindingValue(ref=BILATERAL)
    )
    assert [w.spec_id for w in part.warnings if w.code == "denominator_unverified"] == [
        part.spec.spec_id
    ]


def test_an_inclusive_answer_counts_the_recipients_of_both_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The table identity reads total ODA alone, which has no row to Kenya, yet both lines'
    recipients are counted.
    """
    patched_coverage(monkeypatch, IMPUTED_ONLY)

    with answering(AnswerProfile(counts_recent_parties=True)):
        part = resolve_fresh("H2", held=IMPUTED_ONLY)

    resolved = part.spec.resolved
    assert resolved.headline is not None
    beside = resolved.headline.recent_parties
    assert beside is not None
    assert beside[resolved.headline.year]["destination"] == 2
    assert resolved.headline.role_counts["financingRecipient"] == 2
    assert resolved.scope is not None
    assert [member.ref for member in resolved.scope.members] == [ETH, KEN]
    assert [(f.role, f.member_count) for f in resolved.role_axis_facts or ()] == [
        ("destination", 2)
    ]
    # The warning has its count in its words alone, as "both" for two.
    (defaulted,) = [w.message for w in part.warnings if w.code == "role_scope_defaulted"]
    assert "both recipients" in defaulted


_RESIDUALS = ("DACAfricaUnallocated", "DACAsiaUnallocated")
_WITH_RESIDUALS = {**HELD, **{(DAC2A_MEMBER, FRA, residual): 5 for residual in _RESIDUALS}}
"""The two regional lines are declared `residual` on DAC2a's recipient side."""


@pytest.mark.parametrize("scenario", ["H1", "H2"])
def test_an_answer_counts_its_residual_recipients_apart_from_its_parties(
    scenario: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    patched_coverage(monkeypatch, _WITH_RESIDUALS)

    part = resolve_fresh(scenario, held=_WITH_RESIDUALS)

    resolved = part.spec.resolved
    assert [(f.role, f.member_count, f.residual_count) for f in resolved.role_axis_facts or ()] == [
        ("destination", 3, 2)
    ]
    assert resolved.scope is not None
    assert [member.ref for member in resolved.scope.members] == sorted((ETH, *_RESIDUALS))
    (defaulted,) = [w.message for w in part.warnings if w.code == "role_scope_defaulted"]
    assert "covers the one recipient and 2 unallocated amounts with data" in defaulted
    assert resolved.rendered_sentence is not None
    assert " to Ethiopia and 2 unallocated amounts " in resolved.rendered_sentence


def test_an_inclusive_answer_lists_the_parties_its_role_axis_fact_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patched_coverage(monkeypatch, IMPUTED_ONLY)
    served_parties = scope_composite.served_parties

    def reaching_a_total(served: Any, coverage: Any) -> Any:
        held = served_parties(served, coverage)
        return {**held, "recipient": held["recipient"] | {ALL_RECIPIENTS}}

    monkeypatch.setattr(scope_composite, "served_parties", reaching_a_total)

    part = resolve_fresh("H2", held=IMPUTED_ONLY)

    resolved = part.spec.resolved
    assert resolved.scope is not None
    assert [member.ref for member in resolved.scope.members] == [ETH, KEN]
    assert [(f.role, f.member_count) for f in resolved.role_axis_facts or ()] == [
        ("destination", 2)
    ]


@pytest.mark.parametrize(
    ("origin", "destination"),
    [("financingProvider", "financingRecipient"), ("creditor", "debtor")],
)
def test_a_component_counts_the_places_every_role_key_binds(
    _coverage: CoverageIndex, origin: str, destination: str
) -> None:
    """Germany's ODA to Ethiopia has no series, however the identity spells its roles."""
    identity = base_identity(DAC2A).model_dump(mode="json", exclude_none=True)
    del identity["facets"]
    del identity["open_roles"]
    facts = ScopeFacts(
        identity_version="spec1",
        index=get_index(),
        coverage=FakeCoverageService(_coverage).snapshot(),
    )

    def years(entities: dict[str, list[str]]) -> dict[int, int]:
        return dict(
            scope_composite.component_years({**identity, "entities": entities}, facts=facts).counts
        )

    named = years({"origin": [DEU], "destination": [ETH]})
    assert named == years({origin: [DEU], destination: [ETH]})
    assert not any(named.values())


def test_an_inclusive_answer_whose_component_parties_cannot_be_listed_says_so(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The table read counts the bilateral line's recipients alone."""
    patched_coverage(monkeypatch, IMPUTED_ONLY)
    lists_parties = scope_composite.lists_parties

    def unsettled(item: scope_composite.ServedComponent, coverage: CoverageIndex) -> bool:
        return item.component.role != "imputed" and lists_parties(item, coverage)

    monkeypatch.setattr(scope_composite, "lists_parties", unsettled)

    with caplog.at_level(logging.WARNING, logger=scope_composite.__name__):
        part = resolve_fresh("H2", held=IMPUTED_ONLY)

    scope = part.spec.resolved.scope
    assert scope is not None and [member.ref for member in scope.members] == [ETH]
    (record,) = [r for r in caplog.records if r.name == scope_composite.__name__]
    assert (record.levelno, record.args[0]) == (logging.WARNING, DAC2A_INCLUSIVE)


@pytest.mark.parametrize(
    ("scenario", "held", "axes"),
    [
        pytest.param(
            "D2",
            AT_TOTAL,
            {
                "measure_basis": "measure_basis:gross",
                "provider": "provider:bilateral",
            },
            id="D2",
        ),
        pytest.param("D2-ranking", AT_TOTAL_NET, {}, id="D2-ranking"),
    ],
)
def test_a_fresh_answer_naming_no_destination_states_the_scope_of_its_own_identity(
    scenario: str,
    held: dict[tuple[str, str, str], int],
    axes: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The read at the population's total never changes the part's identity or the scope decided on
    it.
    """
    patched_coverage(monkeypatch, held)
    recorded = table_reads(monkeypatch)

    part = resolve_fresh(scenario, held=held)

    assert recorded == [TableRead("answer", False, (DEVELOPING,))]
    identity = part.spec.definition.identity
    assert "destination" not in identity.entities
    assert (identity.facets or {}).get("provenance") == IdentityBindingValue(ref=BILATERAL)
    choices = part.spec.resolved.scope_choices
    assert choices is not None
    assert "destination" not in choices.base.identity.entities
    assert {choice.axis: choice.active for choice in choices.choices} == axes
    offered = [
        option.option_id
        for choice in choices.choices
        if choice.axis == "provider"
        for option in choice.options
    ]
    assert ("provider:contributions" in offered) == (scenario == "D2")


def test_a_fresh_bilateral_answer_s_component_carries_the_bound_population() -> None:
    """The list a client posting the component reads."""
    part = definite_part(
        offline_resolve(
            SCENARIOS["H1"](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )
    )

    choices = part.spec.resolved.scope_choices
    assert choices is not None and choices.compiled.components is not None
    (component,) = choices.compiled.components
    population = destination_population(get_index(), DAC2A)
    assert component.identity.entities["destination"] == list(population.members)
    assert not component.identity.open_roles


# A destination the code index has no row for, so `destination_side` cannot place it.
_UNCLASSIFIED = "DACRecipientOnNoSide"


def withheld_readings(part: DefinitePart) -> list[tuple[str | None, dict[str, Any] | None]]:
    return [
        (w.spec_id, w.params) for w in part.warnings if w.code == "bilateral_reading_unavailable"
    ]


def years_short(monkeypatch: pytest.MonkeyPatch) -> None:
    """The composite covers fewer years than the table."""
    patch_coverage(
        monkeypatch,
        [
            (sv, "dac2a", donor, recipient, [2019, 2020] if recipient == ETH else list(YEARS))
            for (sv, donor, recipient) in HELD
        ],
        role_names=dict.fromkeys((DAC2A_MEMBER, DAC2A_ATTRIBUTED), NAMES),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD")},
    )


def _composite_refuses(pointer: str) -> Callable[[pytest.MonkeyPatch], None]:
    """The bilateral composite refuses what the part binds at `pointer`."""

    def drift(monkeypatch: pytest.MonkeyPatch) -> None:
        served_components = provider_options.served_components

        def refusing(document: dict[str, Any], *, facts: Any) -> Any:
            if document.get("facets", {}).get("provenance", {}).get("ref") == BILATERAL:
                raise CompositeNotServable("refused", ref=BILATERAL, pointer=pointer)
            return served_components(document, facts=facts)

        monkeypatch.setattr(provider_options, "served_components", refusing)

    return drift


def _decision_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def refusing(*_args: Any, **_kwargs: Any) -> Any:
        raise CompositeNotServable("refused", ref=DAC2A_INCLUSIVE, pointer="/slots/0")

    monkeypatch.setattr(scope_decision, "settle_provider", refusing)


@pytest.mark.parametrize(
    ("drift", "params"),
    [
        pytest.param(
            lambda monkeypatch: patched_coverage(
                monkeypatch, {**HELD, (DAC2A_MEMBER, _OFFICIAL, _UNCLASSIFIED): 50}
            ),
            {"why": "destination_unclassified"},
            id="population-unavailable",
        ),
        pytest.param(years_short, {"why": "option_not_covered"}, id="years-not-covered"),
        pytest.param(
            _composite_refuses("/slots/0"),
            {"why": "slot_not_served", "slot": "dac2aAidType"},
            id="slot-refused",
        ),
        pytest.param(
            _composite_refuses("/requested_window"),
            {"why": "option_not_covered"},
            id="window-refused",
        ),
        pytest.param(_decision_raises, {"why": "scope_undecided"}, id="decision-raises"),
    ],
)
def test_a_ranking_over_every_donor_says_when_it_cannot_read_bilateral_destinations(
    monkeypatch: pytest.MonkeyPatch,
    drift: Callable[[pytest.MonkeyPatch], Any],
    params: dict[str, str],
) -> None:
    """A ranking over every donor has no provider axis to say why it reads total ODA, so it warns
    `bilateral_reading_unavailable`.
    """
    drift(monkeypatch)

    part = definite_part(
        offline_resolve(
            SCENARIOS["H6"](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )
    )

    assert (part.spec.definition.identity.facets or {}).get("provenance") is None
    assert withheld_readings(part) == [(part.spec.spec_id, params)]


def test_a_part_with_a_provider_axis_states_an_unavailable_population_on_its_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The provider axis's bilateral option already says why, so no warning."""
    every_donor = definite_part(
        offline_resolve(
            SCENARIOS["H6"](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )
    )
    patched_coverage(monkeypatch, {**HELD, (DAC2A_MEMBER, FRA, _UNCLASSIFIED): 50})

    donor = definite_part(
        offline_resolve(
            SCENARIOS["H1"](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )
    )

    choices = donor.spec.resolved.scope_choices
    assert choices is not None
    (provider_choice,) = (c for c in choices.choices if c.axis == "provider")
    bilateral = next(o for o in provider_choice.options if o.option_id == "provider:bilateral")
    assert bilateral.availability.detail == {"why": "destination_unclassified"}
    assert (withheld_readings(donor), withheld_readings(every_donor)) == ([], [])


TOTAL_YEARS = tuple(range(2017, 2022))
# The composite lacks the table's newest year.
COMPOSITE_BEHIND = {key: TOTAL_YEARS[:-1] if key[2] == ETH else TOTAL_YEARS for key in HELD}
# The reverse: the composite has every year the table's newest five do.
COMPOSITE_AHEAD = {
    key: TOTAL_YEARS[:-1] if key[2] in (AGENCY, ALL_RECIPIENTS) else TOTAL_YEARS for key in HELD
}


def ragged(
    monkeypatch: pytest.MonkeyPatch, years: dict[tuple[str, str, str], tuple[int, ...]]
) -> FakeSdmxClient:
    patch_coverage(
        monkeypatch,
        [
            (sv, "dac2a", donor, recipient, list(span))
            for (sv, donor, recipient), span in years.items()
        ],
        role_names=dict.fromkeys((DAC2A_MEMBER, DAC2A_ATTRIBUTED), NAMES),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD")},
    )
    observations: dict[str, dict] = {}
    for (sv, donor, recipient), span in years.items():
        facet = Facet(
            earliest_date=str(span[0]),
            latest_date=str(span[-1]),
            obs_count=len(span),
            dates=tuple(str(y) for y in span),
            values=(float(HELD[sv, donor, recipient]),) * len(span),
            provenance_id=DAC2A,
            unit="USD",
            facet_id="dac2a",
        )
        key = (("financingProvider", donor), ("financingRecipient", recipient))
        observations.setdefault(sv, {})[key] = [facet]
    return FakeSdmxClient(observations=observations, availability={})


def trailing(scenario: str) -> ResolveRequest:
    (part,) = SCENARIOS[scenario]().input.parts
    return ResolveRequest(
        input=ParsedInput(
            parts=[part.model_copy(update={"time_text": "the last five years"})],
            user_message=SCENARIOS[scenario]().input.user_message,
        )
    )


@pytest.mark.parametrize(
    ("years", "composite"),
    [
        # The settled range ends in 2021, a year the bilateral destinations lack.
        pytest.param(COMPOSITE_BEHIND, False, id="composite-behind"),
        pytest.param(COMPOSITE_AHEAD, True, id="composite-ahead"),
    ],
)
@pytest.mark.parametrize("scenario", ["H1", "H6"])
def test_a_trailing_request_reads_the_reading_its_settled_range_allows(
    scenario: str,
    years: dict[tuple[str, str, str], tuple[int, ...]],
    composite: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The composite is named exactly when it has every year of the settled range."""
    sdmx = ragged(monkeypatch, years)

    fresh = definite_part(
        offline_resolve(
            trailing(scenario),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=sdmx,
        )
    )
    again = definite_part(
        offline_resolve(
            definition_request(fresh.spec.definition.identity),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=sdmx,
        )
    )

    pin = (fresh.spec.definition.identity.facets or {}).get("provenance")
    assert (pin == IdentityBindingValue(ref=BILATERAL)) == composite
    choices = fresh.spec.resolved.scope_choices
    assert choices is not None
    if scenario == "H6":
        # A ranking over every donor has no provider axis to state the reason on.
        assert [params for _spec_id, params in withheld_readings(fresh)] == (
            [] if composite else [{"why": "option_not_covered"}]
        )
    else:
        (provider_choice,) = (c for c in choices.choices if c.axis == "provider")
        bilateral = next(o for o in provider_choice.options if o.option_id == "provider:bilateral")
        assert bilateral.availability.code == (None if composite else "option_not_covered")
    # A resubmit does not raise the trailing words' stale-year departure.
    words = frozenset({"date_coverage_partial"})
    assert again.spec.spec_id == fresh.spec.spec_id
    assert answer(again.spec, again, words=words) == answer(fresh.spec, fresh, words=words)


# A row takes the monkeypatch and returns the answer's read over an SDMX double.
type _AnswerOf = Callable[[pytest.MonkeyPatch], Callable[[FakeSdmxClient], Spec]]


def _answered(request_of: Callable[[], ResolveRequest]) -> _AnswerOf:
    def prepare(_monkeypatch: pytest.MonkeyPatch) -> Callable[[FakeSdmxClient], Spec]:
        def answer(sdmx: FakeSdmxClient) -> Spec:
            return definite_part(
                offline_resolve(
                    request_of(),
                    graph=graph_with_parties(),
                    llm=ScriptedLLM(VARIABLE),
                    sdmx=sdmx,
                )
            ).spec

        return answer

    return prepare


def _nearest_real(monkeypatch: pytest.MonkeyPatch) -> Callable[[FakeSdmxClient], Spec]:
    """The fake graph resolves no relaxed query, so the relaxed read answers with the part's read,
    stood in before the reads are counted.
    """
    answered: list[Any] = []
    monkeypatch.setattr(role_resolve, "graph_confirm_resolve", lambda **_kwargs: answered[0])

    def suggest(sdmx: FakeSdmxClient) -> Spec:
        state = ended_state(monkeypatch, "H1", sdmx=sdmx)
        answered.append(state.mat_result)
        level = (
            state.shape_draft,
            Relaxation(
                axis="what", property_dcid="measurementDenominator", dropped_value_dcids=["x"]
            ),
        )
        near = asyncio.run(phase_place_materialise._nearest_real_for(state, level=level))
        assert near is not None
        (suggestion,) = near
        return suggestion

    return suggest


@pytest.mark.parametrize(
    ("answer_of", "years", "source", "reads"),
    [
        *(
            pytest.param(
                _answered(SCENARIOS[scenario]), None, source, [("answer", True)], id=scenario
            )
            for scenario, source in (
                ("H1", BILATERAL),
                ("H6", BILATERAL),
            )
        ),
        # A default request resolves the imputed component once, with no preview.
        pytest.param(
            _answered(SCENARIOS["H2"]),
            None,
            DAC2A_INCLUSIVE,
            [("answer", True), ("resubmit", True)],
            id="H2",
        ),
        pytest.param(
            _answered(lambda: trailing("H1")),
            COMPOSITE_AHEAD,
            BILATERAL,
            [("answer", True)],
            id="trailing",
        ),
        pytest.param(
            _answered(lambda: definition_request(base_identity(BILATERAL))),
            None,
            BILATERAL,
            [("resubmit", True)],
            id="resubmit",
        ),
        # The control: one read of the whole table.
        pytest.param(_answered(SCENARIOS["H5"]), None, None, [("answer", False)], id="H5"),
        # A suggestion reads its relaxed query once, within the population.
        pytest.param(
            _nearest_real,
            None,
            BILATERAL,
            [("answer", True), ("nearest-real", True)],
            id="nearest-real",
        ),
    ],
)
def test_a_part_settling_on_a_population_composite_reads_its_table_once_within_it(
    answer_of: _AnswerOf,
    years: dict[tuple[str, str, str], tuple[int, ...]] | None,
    source: str | None,
    reads: list[tuple[str, bool]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A part settling on a population composite reads its table once, within the population."""
    sdmx = fake_sdmx() if years is None else ragged(monkeypatch, years)
    answer = answer_of(monkeypatch)
    recorded = table_reads(monkeypatch)

    spec = answer(sdmx)

    pin = (spec.definition.identity.facets or {}).get("provenance")
    assert (pin.ref if isinstance(pin, IdentityBindingValue) else None) == source
    assert counted(recorded) == reads


def test_a_donor_with_no_total_oda_rows_answers_no_observations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held = {key: value for key, value in HELD.items() if key[1] != FRA}
    held[DAC2A_ATTRIBUTED, FRA, ETH] = 7
    patched_coverage(monkeypatch, held)
    response = offline_resolve(
        SCENARIOS["H1"](),
        graph=graph_with_parties(),
        llm=ScriptedLLM(VARIABLE),
        sdmx=fake_sdmx(held),
    )

    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, NoDataPart)
    assert part.no_data.reason == "no_observations"


# The bilateral line from France at the developing countries' total.
_AT_DEVELOPING = {**AT_TOTAL, (DAC2A_ATTRIBUTED, FRA, DEVELOPING): 9}


def _france_answer(recipient: str | None) -> DefinitePart:
    entities = [FRANCE, *([("to", recipient)] if recipient else [])]
    message = "official development assistance from France" + (
        f" to {recipient}" if recipient else ""
    )
    return definite_part(
        offline_resolve(
            fresh_request(entities, message=message, open_role=None),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(_AT_DEVELOPING),
        )
    )


def _under_total_oda(part: DefinitePart) -> PartScope | Refusal | WholeRefusal:
    choices = part.spec.resolved.scope_choices
    assert choices is not None
    switch = Entry(
        axis="provider",
        option_id="provider:contributions",
        provenance="explicit",
        origin=ChoiceOrigin(choice_id=f"{part.spec.spec_id}:provider"),
    )
    return edited_scope(choices.base.identity, [switch])


def _described_at(scope: PartScope, held: dict[tuple[str, str, str], int]) -> DefinitePart:
    return definite_part(
        offline_resolve(
            describe_request(scope.compiled.identity),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(held),
        )
    )


def test_developing_countries_keep_their_recipient_through_the_bilateral_composite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Total ODA to the bilateral side has no core contribution, so no switch to total ODA is
    offered.
    """
    patched_coverage(monkeypatch, _AT_DEVELOPING)

    named = _france_answer("developing countries")
    unnamed = _france_answer(None)

    choices = named.spec.resolved.scope_choices
    assert choices is not None
    assert named.spec.definition.identity.entities["destination"] == [DEVELOPING]
    assert choices.base.identity.entities["destination"] == [DEVELOPING]
    assert resolve_resubmit(named.spec.definition.identity, held=_AT_DEVELOPING).spec.spec_id == (
        named.spec.spec_id
    )
    (total,) = [
        option
        for choice in choices.choices
        for option in choice.options
        if option.option_id == "provider:contributions"
    ]
    assert (total.availability.status, total.availability.code) == (
        "unavailable",
        "provider_not_offered",
    )
    refused = _under_total_oda(named)
    assert isinstance(refused, Refusal)
    assert refused.code == "requested_option_unavailable"
    at_all = {**_AT_DEVELOPING, (DAC2A_MEMBER, FRA, ALL_RECIPIENTS): 500}
    patched_coverage(monkeypatch, at_all)
    total_oda = _under_total_oda(unnamed)
    assert isinstance(total_oda, PartScope), total_oda
    switched = _described_at(total_oda, at_all).spec.definition.identity
    assert switched.entities["destination"] == [ALL_RECIPIENTS]
    assert not switched.open_roles
    assert (switched.facets or {}).get("provenance") is None


def _whole_of(part: DefinitePart) -> PartScope:
    choices = part.spec.resolved.scope_choices
    assert choices is not None
    whole = edited_scope(
        choices.base.identity, choices.entries, whole=WholeRequest(axis="provider")
    )
    assert isinstance(whole, PartScope), whole
    return whole


@pytest.mark.parametrize("recipient", ["developing countries", None], ids=["named", "unnamed"])
def test_france_s_provider_whole_is_total_oda_to_all_recipients(
    monkeypatch: pytest.MonkeyPatch, recipient: str | None
) -> None:
    """The provider whole rebinds the recipient side (`ProviderWhole.recipient`), so the pair holds
    on the composite where the switch alone is refused.
    """
    patched_coverage(monkeypatch, _AT_DEVELOPING)
    part = _france_answer(recipient)
    at_all = {**_AT_DEVELOPING, (DAC2A_MEMBER, FRA, ALL_RECIPIENTS): 500}
    patched_coverage(monkeypatch, at_all)

    scope = _whole_of(part)
    whole = _described_at(scope, at_all)

    identity = whole.spec.definition.identity
    assert identity.entities["destination"] == [ALL_RECIPIENTS]
    assert not identity.open_roles
    assert (identity.facets or {}).get("provenance") is None
    assert scope.derived is not None
    assert (scope.derived.whole.option_id, scope.derived.rebind) == (
        "provider:contributions",
        f"recipient:{ALL_RECIPIENTS}",
    )
    assert scope.derived.part.spec_id == part.spec.spec_id
    assert_the_part_is_withdrawn_under_each_id_it_has(part.spec, whole.spec, scope)
    again = edited_scope(scope.base.identity, scope.entries)
    assert isinstance(again, PartScope), again
    assert again.compiled.spec_id == whole.spec.spec_id


def test_a_plain_switch_to_total_oda_on_the_developing_countries_composite_still_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at_all = {**_AT_DEVELOPING, (DAC2A_MEMBER, FRA, ALL_RECIPIENTS): 500}
    patched_coverage(monkeypatch, at_all)
    named = _france_answer("developing countries")

    refused = _under_total_oda(named)

    assert isinstance(refused, Refusal)
    assert (refused.code, refused.entry) == ("requested_option_unavailable", 0)
