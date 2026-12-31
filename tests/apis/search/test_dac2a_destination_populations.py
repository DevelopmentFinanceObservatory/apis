"""A DAC2a composite that counts bilateral flows reads bilateral-side destinations alone, at
Search's identity resubmit door, at its observations preview, and on a fresh answer.

DAC2a aid type 206 holds a row for each multilateral agency and a `DACAllRecipients` row
spanning both sides, so an open destination that reads every row counts core contributions
beside the countries' rows. The fixture holds France's 206 to Ethiopia, to the European
Commission and to `DACAllRecipients`, and its imputed 106 to Ethiopia.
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
    DatasetResubmitInput,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityEntry,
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
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope import composite as scope_composite
from dfo_apis.search.scope.axes import provider, provider_options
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
from search.engine.events import ObservationsEvent
from search.engine.region import (
    candidates,
    phase_answer,
    phase_place_materialise,
    pipeline,
    promote_materialise,
    scope_decision,
)
from search.engine.region.result import (
    RegionResult,
)
from search.engine.region.state import ResolveState
from tests.apis.search.scope.test_whole import assert_the_part_is_withdrawn_under_each_id_it_has
from tests.apis.search.support._fake_coverage import FakeCoverageService, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    MATERIALISE_BASE_URL,
    ObsFacetFixture,
    build_materialise_double,
    offline_events,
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
# What each (stat var, donor, recipient) holds in every year.
HELD = {
    (DAC2A_MEMBER, FRA, ETH): 100,
    (DAC2A_MEMBER, FRA, AGENCY): 200,
    (DAC2A_MEMBER, FRA, ALL_RECIPIENTS): 500,
    (DAC2A_ATTRIBUTED, FRA, ETH): 7,
    (DAC2A_MEMBER, _OFFICIAL, ETH): 900,
    (DAC2A_MEMBER, _OFFICIAL, AGENCY): 300,
    # Germany's total ODA in the window went to the agency alone.
    (DAC2A_MEMBER, DEU, AGENCY): 400,
}
SPURIOUS = {AGENCY, ALL_RECIPIENTS}


# The imputed line holds a recipient France's total ODA holds no row to, so an inclusive answer
# lists one recipient its bilateral table lacks.
IMPUTED_ONLY = {**HELD, (DAC2A_ATTRIBUTED, FRA, KEN): 11}

# The bilateral population's total (`RolePopulation.total`), which a composite naming no
# destination binds in its place.
DEVELOPING = "DACDevelopingCountries"
# Rows at the population's total in place of the total spanning both sides, so a part naming
# no destination reads the bilateral composite at that total.
AT_TOTAL = {
    **{key: value for key, value in HELD.items() if key[2] != ALL_RECIPIENTS},
    (DAC2A_MEMBER, FRA, DEVELOPING): 150,
}
# DAC2a's net member of the gross one. The top donors are a question about the donors
# (`Frame.asked_directions`), which DAC2a counts on its net convention
# (`phase_election._part_basis`), and no named place lets the coverage settle the part on
# the gross default, so the ranking reads the net member: `_AT_TOTAL` with each gross row
# held at net too.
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
    """The whole-total fixture graph holding every party a population read posts, as the
    resubmit's reference check reads them."""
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
    """The materialise graph and SDMX doubles an open destination's preview reads per pair,
    holding the same series as `_sdmx`."""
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


def resubmit_request(
    identity: BaseIdentity, *, observations: bool = False, scope_entries: list[Entry] | None = None
) -> ResolveRequest:
    return ResolveRequest(
        input=DatasetResubmitInput(
            entries=[
                ResubmitIdentityEntry(
                    variable_text=VARIABLE, identity=identity, scope_entries=scope_entries
                )
            ]
        ),
        response_options=ResolveOptions(include_observations=observations),
    )


@dataclass(frozen=True)
class TableRead:
    """One read of a part's table: the step that made it (`answer` for a fresh part's read,
    `resubmit` for a posted identity's, `candidate` for a reading beside the answer,
    `nearest-real` for a suggestion's relaxed query), whether an open axis was discovered
    within a population's members, and the recipients the read binds. A nearest-real read
    names its places as subjects, not by role (`role_resolve.graph_confirm_resolve`), so its
    recipients are None."""

    step: str
    within: bool
    recipients: tuple[str, ...] | None


# Every function a part's table is read through, by the step that calls it. A nearest-real
# suggestion's relaxed query reads through `graph_confirm_resolve` by its module attribute
# (`grounding._relaxed_binding_suggestion`), which no other step reads it through.
_READ_SITES = {
    "answer": (phase_place_materialise, "run_materialise"),
    "resubmit": (promote_materialise, "run_materialise"),
    "candidate": (candidates, "materialise"),
    "nearest-real": (role_resolve, "graph_confirm_resolve"),
}


def table_reads(monkeypatch: pytest.MonkeyPatch) -> list[TableRead]:
    """Every read of a part's table from here on, in order, recorded where each step calls
    the read (`_READ_SITES`)."""
    reads: list[TableRead] = []

    def counting(step: str, read: Callable[..., Any]) -> Callable[..., Any]:
        def counted(*args: Any, within: Any, **kwargs: Any) -> Any:
            # The role-keyed entities, the third positional argument of every read but the
            # nearest-real one, which names its places as subject dcids.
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
    """Each read's step and whether it was made within a population."""
    return [(read.step, read.within) for read in reads]


def definite_part(response: Any) -> DefinitePart:
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


def ended_state(
    monkeypatch: pytest.MonkeyPatch, scenario: str, *, sdmx: FakeSdmxClient | None = None
) -> ResolveState:
    """The state a fresh answer of `scenario` ends its pass with, read over `sdmx`, else the
    test's held rows (`_sdmx`): its shape, bindings and place, and the read that elected its
    reading."""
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
            resubmit_request(identity),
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
    """Each series of the streamed preview of `identity` as (stat var, destination, 2021 value)."""
    materialise_graph, materialise_sdmx = materialise()
    events = offline_events(
        resubmit_request(identity, observations=True),
        graph=graph_with_parties(),
        llm=ScriptedLLM(VARIABLE),
        sdmx=fake_sdmx(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        stream_slot_options=True,
    )
    (event,) = [e for e in events if isinstance(e, ObservationsEvent)]
    read: list[tuple[str, str, float]] = []
    for series in event.observations.series:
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
# H1 to H6 of the headline set that read DAC2a: France with every recipient open, with the
# inclusive scope stated, to all recipients, and every donor with no provider axis.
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
    # H1 asking for the latest year.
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
    # A part naming no destination, read over `_AT_TOTAL`: France's ODA, and the top donors.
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
    """What a fresh answer and a resubmit of its definition both state, without the warnings
    whose codes `words` names, which the request's own words raise."""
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
    """The conversion catalogue in which each currency has a rate in `rate_years` and each
    provider a deflator in `deflator_years`, and the clients a request over `graph` reads the
    tables with."""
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
    """`request`, whose one part asks for its values in `unit_text`."""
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
    """The answer to `scenario` asked in `unit_text`, and to its definition posted back, where
    France has a deflator in `deflator_years` (`conversion_doubles`)."""
    patched_coverage(monkeypatch, HELD, unit="CurrencyUSD")
    graph = graph_with_parties()
    catalogue, clients = conversion_doubles(
        graph, rate_years=rate_years, deflator_years={FRA: deflator_years}
    )

    def answered(request: ResolveRequest) -> DefinitePart:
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
        again = answered(resubmit_request(fresh.spec.definition.identity, scope_entries=[]))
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
    """Constant prices serve the scope the question states, the imputed line included. France's
    deflators lack 2020 alone. The question keeps 2019 and 2021, as a resubmit of
    its definition does, and names the year left out. The scope's components, the headline,
    and the download count the same years."""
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
    """France's flows to all recipients read DAC2a itself, with no composite. The question
    keeps 2019 and 2021 and names 2020, as its definition posted back does."""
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
    """The euro has no rate for 2019, which a `latest` answer does not serve."""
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
    """What a fresh part and a resubmit of its definition must both state: its definition
    and spec_id, its scope, entities, headline, coverage, StatVar counts, measure label,
    provenance facet, data years and download, its warnings, and its departures without the
    words they quote."""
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


# The headline fields that say whether the request named the years it reads, which the door
# decides. A fresh `latest` request names no year, and a resubmit posts the year elected.
_DOOR_FACTS = ("named_window", "year_named")


@pytest.mark.parametrize("scenario", ["H1", "H2", "H6", "H5", "H1-latest"])
def test_a_fresh_composite_answer_reads_every_field_a_resubmit_reads(
    scenario: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every field of a fresh composite answer the rows it read decide is a resubmit's of
    its definition (`_shared_fields`), as for the plain table answer H5, the control.

    The fields the two doors state differently for the plain table too are left out: the
    trace's `query_qualifiers`, `slot_filters` provenance and `default_reading`, which the
    request's words decide, `available_at_place`, `inapplicable_slots`, and the region's
    `observation_entities`, `served_members`, `preview_read` and `served_filter`, which
    each door builds from its own read.

    The headline's `named_window` and `year_named` are door facts too (`_DOOR_FACTS`). A
    fresh `latest` request names no year, and a resubmit's identity carries the year its
    definition elected, so it names that year. Its figures and window of data are the
    same."""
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
    """A `latest` request answered as the bilateral composite states "Latest year with data"
    in its byline, fresh and resubmitted. The composite's identity holds the year its lines
    elect in place of `latest` (`provider.elect_latest_window`), since the Datasets mint
    refuses a composite's `latest` window, so only the fresh answer's trace says the request
    asked for the latest year (`heading._asks_latest`), and the resubmit states no label."""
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
        # All recipients spans both sides, so the default reads total ODA there.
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
    """A fresh answer settled on the bilateral composite whose population holds no row in
    the window answers what a resubmit of its definition answers, no_data, under the
    request's own words, and never the whole table's read of the agency. The coverage the
    decision reads offers the composite only where it serves a year, so the decision is made
    to elect it here, as a coverage snapshot the read disagrees with would."""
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
        # The plain table answer, the control.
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
    """A part's one read, made within the composite's population, that crosses its deadline
    or loses its read raises the error a whole-table read raises, for the request's door to
    answer as it answers any lost read."""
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
    """A warning the pass raised before it read the elected shape, here one standing for the
    request's words, stays on a fresh answer read again within its composite's population,
    beside that read's own; the whole-table read's role scope does not."""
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
    """Make the coverage a scope reads offer the bilateral composite whatever years it
    serves, as a snapshot the read disagrees with would."""
    bilateral_option = provider_options.bilateral_option

    def available(*args: Any) -> Any:
        option = bilateral_option(*args)
        return option.model_copy(update={"availability": OptionAvailability(status="available")})

    monkeypatch.setattr(provider, "bilateral_option", available)


def test_a_composite_answer_keeps_a_denominator_its_words_name_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`denominator_unverified` holds the base the question's words name against the shape
    the answer reads, and no row decides it, so the warning raised once the read is
    interpreted stands on a fresh answer read again within its composite's population. The
    words are named at that check, so no earlier quantity gate reads them."""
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
    """A fresh inclusive answer's scope, role axis fact and defaulted-scope warning count the
    recipients of the bilateral and imputed lines together, as its headline and the mint's
    frame do: the table identity it was resolved for reads total ODA alone, which holds no row
    to Kenya. The counts beside its year, which `/v2` states, read both lines too."""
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
    # The warning carries its count in its words alone, as "both" for two.
    (defaulted,) = [w.message for w in part.warnings if w.code == "role_scope_defaulted"]
    assert "both recipients" in defaulted


_RESIDUALS = ("DACAfricaUnallocated", "DACAsiaUnallocated")
_WITH_RESIDUALS = {**HELD, **{(DAC2A_MEMBER, FRA, residual): 5 for residual in _RESIDUALS}}
"""France's rows beside two regional lines unallocated by country, which the code index
declares `residual` on DAC2a's recipient side."""


@pytest.mark.parametrize("scenario", ["H1", "H2"])
def test_an_answer_counts_its_residual_recipients_apart_from_its_parties(
    scenario: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A table answer and a composite one count three members, Ethiopia and two unallocated
    lines, of which the role axis fact counts the two lines as residual, and the
    defaulted-scope warning names Ethiopia as the one recipient beside the two unallocated
    amounts, and the heading names Ethiopia beside them. The scope lists all three, sorted
    by ref in both answers, as the frame holds them."""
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
    """Where a component's series reach a total on the open axis, here `DACAllRecipients`,
    an inclusive answer's scope lists the recipients its role axis fact counts, so the total
    the count leaves out is no member either."""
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
    """A component's years count the series under the places its entities bind whatever
    key names the role (`role_key_axis`), as its destinations are bound: Germany's ODA to
    Ethiopia holds no series, however the identity spells its roles."""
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
    """Where the snapshot cannot list the parties of a component serving a year, an
    inclusive answer keeps the open axes of its table read, which count the bilateral line's
    recipients alone, and logs a WARNING naming the composite and the component."""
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
    """A fresh answer naming no destination reads the bilateral composite at the population's
    total, and that read never changes the part's identity or the scope decided on it: the
    answer and its scope's base name no destination, and France's part keeps its provider
    switch to total ODA, contributions included. The one read names the population's
    total, `DACDevelopingCountries`, and the composite identity names none."""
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
    """The compiled scope's component identity is the one the mint reads: its destination
    bound to the population's members, the list a client posting the component reads."""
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


# A DAC2a destination the code index holds no row for, so `destination_side` cannot place it and
# the bilateral population is unavailable (`dfo_data_tools.indexes.code_index.model.composites.population_check`).
_UNCLASSIFIED = "DACRecipientOnNoSide"


def withheld_readings(part: DefinitePart) -> list[tuple[str | None, dict[str, Any] | None]]:
    """The spec_id and params of each `bilateral_reading_unavailable` warning `part` holds."""
    return [
        (w.spec_id, w.params) for w in part.warnings if w.code == "bilateral_reading_unavailable"
    ]


def years_short(monkeypatch: pytest.MonkeyPatch) -> None:
    """Coverage where the bilateral destinations hold every donor's rows in 2019 and 2020
    alone, while the agency's rows run to 2021, so the composite covers fewer years than the
    table."""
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
    """A drift under which the bilateral composite refuses what the part binds at
    `pointer`."""

    def drift(monkeypatch: pytest.MonkeyPatch) -> None:
        served_components = provider_options.served_components

        def refusing(document: dict[str, Any], *, facts: Any) -> Any:
            if document.get("facets", {}).get("provenance", {}).get("ref") == BILATERAL:
                raise CompositeNotServable("refused", ref=BILATERAL, pointer=pointer)
            return served_components(document, facts=facts)

        monkeypatch.setattr(provider_options, "served_components", refusing)

    return drift


def _decision_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """The part's scope decision raises once the bilateral default has read it."""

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
    """A fresh ranking over every donor has no provider axis to state why it reads total ODA,
    so where the bilateral default cannot apply, for a population `destination_side` cannot
    fully place, a composite covering fewer years than the answer or none the window reaches, a
    composite refusing a slot the part binds, or a scope decision that raises, it warns
    `bilateral_reading_unavailable` on its own spec_id with the registered reason, and the
    slot's property for a slot it cannot serve."""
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
    """A donor's part has a provider axis, whose bilateral option already says why it is not
    offered, so it carries no `bilateral_reading_unavailable` warning; a ranking over every
    donor that reads the composite carries none either."""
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
# What each series holds when the bilateral destinations' rows end a year before the rows
# of the total spanning both sides, and the agency's, so the composite lacks the table's
# newest year.
COMPOSITE_BEHIND = {key: TOTAL_YEARS[:-1] if key[2] == ETH else TOTAL_YEARS for key in HELD}
# The reverse. The total spanning both sides ends a year before the destinations, so the
# composite holds every year the table's newest five do.
COMPOSITE_AHEAD = {
    key: TOTAL_YEARS[:-1] if key[2] in (AGENCY, ALL_RECIPIENTS) else TOTAL_YEARS for key in HELD
}


def ragged(
    monkeypatch: pytest.MonkeyPatch, years: dict[tuple[str, str, str], tuple[int, ...]]
) -> FakeSdmxClient:
    """Coverage and an SDMX double where each series holds the years `years` gives it."""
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
    """Series ending in different years settle "the last five years" on the newest years
    the table holds, and the answer names the bilateral composite exactly when the
    composite holds every year of that range; otherwise it states
    `bilateral_reading_unavailable`. A resubmit of its definition answers the same."""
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
            resubmit_request(fresh.spec.definition.identity),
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
    # The trailing words' stale-year departure, which a resubmit of the definition does not
    # raise, is left out.
    words = frozenset({"date_coverage_partial"})
    assert again.spec.spec_id == fresh.spec.spec_id
    assert answer(again.spec, again, words=words) == answer(fresh.spec, fresh, words=words)


# A row of the read-count test: given the test's monkeypatch, the reads its answer needs
# stood in for, it returns the answer's read over an SDMX double, made once the reads are
# counted.
type _AnswerOf = Callable[[pytest.MonkeyPatch], Callable[[FakeSdmxClient], Spec]]


def _answered(request_of: Callable[[], ResolveRequest]) -> _AnswerOf:
    """The Spec a part posted as `request_of` answers."""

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
    """The level suggestion of a fresh H1 answer, its elected shape under the same bindings.
    The fake graph resolves no relaxed query, so the relaxed read answers with the part's
    own read of the population, stood in before the reads are counted."""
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
            _answered(lambda: resubmit_request(base_identity(BILATERAL))),
            None,
            BILATERAL,
            [("resubmit", True)],
            id="resubmit",
        ),
        # The plain table answer, the control, makes one read of the whole table.
        pytest.param(_answered(SCENARIOS["H5"]), None, None, [("answer", False)], id="H5"),
        # A suggestion beside the answer reads its relaxed query once, within the population.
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
    """A part settling on a composite that binds a population reads its table once, within
    the population, fresh or resubmitted, as the plain table answer reads its table once
    whole. A nearest-real suggestion settling on the composite reads its own query once,
    within the population, beside the answer's read."""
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
    """A donor holding no 206 row has no observation in the table read, so the part answers
    no_data with `no_observations`, as the table read alone would, where the composite's
    population read has no row to hold either. The fixture offers no sibling reading, so
    `_reelect_zero_observation_sibling` has nothing to elect."""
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


# The bilateral line from France at the developing countries' total, beside `_AT_TOTAL`.
_AT_DEVELOPING = {**AT_TOTAL, (DAC2A_ATTRIBUTED, FRA, DEVELOPING): 9}


def _france_answer(recipient: str | None) -> DefinitePart:
    """The fresh answer for ODA from France, to `recipient` or to no recipient named."""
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


def _under_total_oda(
    part: DefinitePart, held: dict[tuple[str, str, str], int] = _AT_DEVELOPING
) -> DefinitePart:
    """`part`'s scope base resubmitted under `provider:contributions`, DAC2a's total ODA,
    read over `held`."""
    choices = part.spec.resolved.scope_choices
    assert choices is not None
    switch = Entry(
        axis="provider",
        option_id="provider:contributions",
        provenance="explicit",
        origin=ChoiceOrigin(choice_id=f"{part.spec.spec_id}:provider"),
    )
    return definite_part(
        offline_resolve(
            ResolveRequest(
                input=DatasetResubmitInput(
                    entries=[
                        ResubmitIdentityEntry(
                            variable_text=VARIABLE,
                            identity=choices.base.identity,
                            scope_entries=[switch],
                        )
                    ]
                )
            ),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(held),
        )
    )


def test_developing_countries_keep_their_recipient_through_the_bilateral_composite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ "France ODA to developing countries" reads DAC2a's bilateral composite naming
    `DACDevelopingCountries`, in its identity and in its scope's base, and a resubmit of it
    answers the same Spec. Total ODA to the bilateral side holds no core contribution, so
    its scope offers no switch to total ODA (`destination_bilateral`) and a resubmit asking
    for one refuses, where France's ODA to no recipient named switches to total ODA to all
    recipients, the published total of both sides."""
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
    with pytest.raises(EngineInputError) as refused:
        _under_total_oda(named)
    assert refused.value.code == "requested_option_unavailable"
    at_all = {**_AT_DEVELOPING, (DAC2A_MEMBER, FRA, ALL_RECIPIENTS): 500}
    patched_coverage(monkeypatch, at_all)
    switched = _under_total_oda(unnamed, at_all).spec.definition.identity
    assert switched.entities["destination"] == [ALL_RECIPIENTS]
    assert not switched.open_roles
    assert (switched.facets or {}).get("provenance") is None


def _whole_of(part: DefinitePart, held: dict[tuple[str, str, str], int]) -> DefinitePart:
    """The provider whole of `part`, its scope's base and entries resubmitted with `whole`,
    read over `held`."""
    choices = part.spec.resolved.scope_choices
    assert choices is not None
    return definite_part(
        offline_resolve(
            ResolveRequest(
                input=DatasetResubmitInput(
                    entries=[
                        ResubmitIdentityEntry(
                            variable_text=VARIABLE,
                            identity=choices.base.identity,
                            scope_entries=choices.entries,
                            whole=WholeRequest(axis="provider"),
                        )
                    ]
                )
            ),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(held),
        )
    )


@pytest.mark.parametrize("recipient", ["developing countries", None], ids=["named", "unnamed"])
def test_france_s_provider_whole_is_total_oda_to_all_recipients(
    monkeypatch: pytest.MonkeyPatch, recipient: str | None
) -> None:
    """DAC2a declares that the provider whole of a part over the whole recipient population
    rebinds the recipient side (`ProviderWhole.recipient`): France's ODA to developing
    countries, whose switch to total ODA alone is refused, and France's ODA to no recipient
    named both take total ODA to all recipients, and `derived` states the rebind. The
    whole's scope base and entries posted again without `whole` answer the same Spec. Compile
    judges the switch to total ODA on the identity the recipient edit produces, so the pair
    holds on the composite where the switch alone is refused."""
    patched_coverage(monkeypatch, _AT_DEVELOPING)
    part = _france_answer(recipient)
    at_all = {**_AT_DEVELOPING, (DAC2A_MEMBER, FRA, ALL_RECIPIENTS): 500}
    patched_coverage(monkeypatch, at_all)

    whole = _whole_of(part, at_all)

    identity = whole.spec.definition.identity
    assert identity.entities["destination"] == [ALL_RECIPIENTS]
    assert not identity.open_roles
    assert (identity.facets or {}).get("provenance") is None
    scope = whole.spec.resolved.scope_choices
    assert scope is not None and scope.derived is not None
    assert (scope.derived.whole.option_id, scope.derived.rebind) == (
        "provider:contributions",
        f"recipient:{ALL_RECIPIENTS}",
    )
    assert scope.derived.part.spec_id == part.spec.spec_id
    assert_the_part_is_withdrawn_under_each_id_it_has(part.spec, whole.spec)
    again = definite_part(
        offline_resolve(
            ResolveRequest(
                input=DatasetResubmitInput(
                    entries=[
                        ResubmitIdentityEntry(
                            variable_text=VARIABLE,
                            identity=scope.base.identity,
                            scope_entries=scope.entries,
                        )
                    ]
                )
            ),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(at_all),
        )
    )
    assert again.spec.spec_id == whole.spec.spec_id


def test_a_plain_switch_to_total_oda_on_the_developing_countries_composite_still_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no recipient edit beside it, the switch to total ODA on France's bilateral ODA to
    developing countries is judged on the composite naming them, where total ODA holds no
    core contribution, and refuses at the entry as before."""
    at_all = {**_AT_DEVELOPING, (DAC2A_MEMBER, FRA, ALL_RECIPIENTS): 500}
    patched_coverage(monkeypatch, at_all)
    named = _france_answer("developing countries")

    with pytest.raises(EngineInputError) as refused:
        _under_total_oda(named, at_all)

    assert (refused.value.code, refused.value.pointer) == (
        "requested_option_unavailable",
        "/input/entries/0/scope_entries/0",
    )
