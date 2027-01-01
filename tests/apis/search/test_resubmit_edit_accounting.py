from __future__ import annotations

import pytest
from pydantic import ValidationError

from dfo_apis.search.models.spec.spec_id import build_spec_identity
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingExact,
    IdentityBindingSet,
    IdentityBindingUnbound,
    IdentityBindingValue,
    IdentityCurrencyRole,
    IdentityFacetValueNationalCurrency,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.runtime.errors import EngineInputError
from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.state import EngineOptions
from tests.apis.search.support._base_identity import (
    GDP_SHAPE,
    make_identity,
    shape_for,
    subject_entity,
    where_slots_for,
)
from tests.apis.search.support._builders import unbound_slot as _unbound_slot
from tests.apis.search.support._builders import value_slot as _value_slot
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import walk_options
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_PURPOSE_SLOT = _value_slot("how", "FlowPurpose", "sector/purpose", "DAC/Health", "Health (Total)")

GDP_SV_DCID = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"
GDP_ENTITY_DCID = "country/IND"


def edited_identity(shape, slots, *, entities=None, facets=None):
    return build_spec_identity(
        shape,
        slots,
        identity_version="spec1",
        entities=entities,
        explicit_facets=facets,
        open_roles=(),
    )[1]


PROVENANCE_DCID = "dc/base/WorldDevelopmentIndicators"
EXTRA_PROVENANCE_DCID = "dc/base/India_NationalAccountsStatistics"

MEASUREMENT_METHOD_A = "dc/measurementMethod/MethodA"
MEASUREMENT_METHOD_B = "dc/measurementMethod/MethodB"


def method_facet(provenance_dcid: str, measurement_method: str, *, dates: list[str]) -> dict:
    return {
        "earliestDate": dates[0],
        "latestDate": dates[-1],
        "obsCount": len(dates),
        "dates": dates,
        "values": [1.0] * len(dates),
        "provenanceId": provenance_dcid,
        "measurementMethod": measurement_method,
    }


class TestMeasurementMethodNarrowsResponseMetadata:
    def test_standard_promote_branch_narrows_the_same_way(self):
        entities = [subject_entity(GDP_ENTITY_DCID)]
        pair_key = f"{GDP_SV_DCID}|{GDP_ENTITY_DCID}"
        graph = FakeGraph(
            obs={
                pair_key: [
                    method_facet(PROVENANCE_DCID, MEASUREMENT_METHOD_A, dates=["2020"]),
                    method_facet(
                        EXTRA_PROVENANCE_DCID, MEASUREMENT_METHOD_B, dates=["2015", "2016"]
                    ),
                ]
            }
        )
        inp = DefinitionPayload(
            identity=edited_identity(
                GDP_SHAPE,
                [
                    _unbound_slot("how", "activitySource", "activity source"),
                    *where_slots_for(entities),
                ],
                entities=entities,
                facets={"measurementMethod": IdentityBindingValue(ref=MEASUREMENT_METHOD_A)},
            ),
        )
        region = resolve_definition(
            identity_version="spec1",
            inp=inp,
            graph=graph,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=walk_options(graph, EngineOptions(include_observations=True)),
        )
        assert region.status == "definite"
        resolved = region.specs[0].resolved

        assert resolved.coverage.observation_count == 1
        sources = {s.ref for s in resolved.trace.resolved_sources}
        assert sources == {PROVENANCE_DCID}
        date_range = resolved.members[0].data_date_range
        assert date_range is not None
        assert date_range.start == "2020"
        assert date_range.end == "2020"


class _CountingObsGraph(FakeGraph):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.obs_batch_calls = 0

    def observation_facets_batch(self, stat_vars, entities, needs_dates=False, *, deadline=None):
        self.obs_batch_calls += 1
        return super().observation_facets_batch(
            stat_vars, entities, needs_dates=needs_dates, deadline=deadline
        )


_INEXPRESSIBLE_UNIT_FACETS = {
    "unit": IdentityFacetValueRequest(request=IdentityUnitRequest(currency="XYZ", prices="current"))
}


class TestInexpressibleUnitHoistedBeforeGraphAccess:
    def test_standard_promote_branch_refuses_before_any_graph_read(self):
        entities = [subject_entity(GDP_ENTITY_DCID)]
        inp = DefinitionPayload(
            identity=edited_identity(
                GDP_SHAPE,
                [
                    _unbound_slot("how", "activitySource", "activity source"),
                    *where_slots_for(entities),
                ],
                entities=entities,
                facets=_INEXPRESSIBLE_UNIT_FACETS,
            ),
        )
        with pytest.raises(EngineInputError) as exc_info:
            resolve_definition(
                identity_version="spec1",
                inp=inp,
                graph=FakeGraph(raise_on_call=True),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                coverage=empty_coverage_snapshot(),
                options=walk_options(FakeGraph(raise_on_call=True)),
            )
        assert exc_info.value.code == "facet_binding_unsupported"
        assert exc_info.value.status == 501
        assert exc_info.value.pointer == "/input/identity/facets/unit"

    def test_hoisted_check_preserves_facet_refusal_semantics_and_public_pointer(self):
        from search.engine.facet_refusals import facet_refusal

        late = facet_refusal(
            FakeGraph(raise_on_call=True),
            ["Some/SV"],
            ["country/USA"],
            _INEXPRESSIBLE_UNIT_FACETS,
            deadline=None,
        )
        assert late is not None

        entities = [subject_entity(GDP_ENTITY_DCID)]
        inp = DefinitionPayload(
            identity=edited_identity(
                GDP_SHAPE,
                [
                    _unbound_slot("how", "activitySource", "activity source"),
                    *where_slots_for(entities),
                ],
                entities=entities,
                facets=_INEXPRESSIBLE_UNIT_FACETS,
            ),
        )
        with pytest.raises(EngineInputError) as exc_info:
            resolve_definition(
                identity_version="spec1",
                inp=inp,
                graph=FakeGraph(raise_on_call=True),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                coverage=empty_coverage_snapshot(),
                options=walk_options(FakeGraph(raise_on_call=True)),
            )
        hoisted = exc_info.value

        assert hoisted.code == late.code
        assert hoisted.status == late.status
        assert str(hoisted) == str(late)
        assert late.pointer == "/input/facets/unit"
        assert hoisted.pointer == "/input/identity/facets/unit"


class TestRefusals:
    def test_duplicate_edited_slot_property_refuses_before_any_graph_read(self):
        entities = [subject_entity(GDP_ENTITY_DCID)]
        base_identity = make_identity(
            GDP_SHAPE,
            slots=[_PURPOSE_SLOT],
            entities=entities,
        )
        duplicate_unbound_slot = base_identity.slots[0].model_copy(
            update={"binding": IdentityBindingUnbound()}
        )
        edited_identity = BaseIdentity.model_validate(
            {
                **base_identity.model_dump(exclude_none=True),
                "slots": [*base_identity.slots, duplicate_unbound_slot],
            }
        )
        assert len(edited_identity.slots) == 2

        inp = DefinitionPayload(
            identity=edited_identity,
        )
        with pytest.raises(EngineInputError) as exc_info:
            resolve_definition(
                identity_version="spec1",
                inp=inp,
                graph=FakeGraph(raise_on_call=True),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                coverage=empty_coverage_snapshot(),
                options=walk_options(FakeGraph(raise_on_call=True)),
            )
        assert exc_info.value.code == "request_invalid"
        assert exc_info.value.pointer == "/input/identity"


class TestExactBindingRefusal:
    def test_exact_slot_in_posted_identity_refuses_before_any_graph_read(self):
        entities = [subject_entity(GDP_ENTITY_DCID)]
        base_identity = make_identity(GDP_SHAPE, slots=[_PURPOSE_SLOT], entities=entities)
        exact_slot = base_identity.slots[0].model_copy(
            update={"binding": IdentityBindingExact(ref="CRSPurposeCode100")}
        )
        edited_identity = BaseIdentity.model_validate(
            {**base_identity.model_dump(exclude_none=True), "slots": [exact_slot]}
        )
        inp = DefinitionPayload(
            identity=edited_identity,
        )
        with pytest.raises(EngineInputError) as exc_info:
            resolve_definition(
                identity_version="spec1",
                inp=inp,
                graph=FakeGraph(raise_on_call=True),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                coverage=empty_coverage_snapshot(),
                options=walk_options(FakeGraph(raise_on_call=True)),
            )
        assert exc_info.value.code == "exact_binding_unsupported"
        assert exc_info.value.status == 501
        assert exc_info.value.pointer == "/input/identity/slots/0/binding"


class TestBaseIdentityCaps:
    def test_slots_over_max_length_raises(self):
        oversized = [_value_slot("what", f"prop{i}", f"prop{i}", "v", "v") for i in range(65)]
        with pytest.raises(ValidationError):
            BaseIdentity(shape=shape_for("s"), slots=oversized)

    def test_entities_over_max_length_raises(self):
        oversized = [subject_entity(f"country/{i:03d}") for i in range(17)]
        with pytest.raises(ValidationError):
            BaseIdentity(shape=shape_for("s"), slots=[], entities=oversized)


_NATIONAL_CURRENCY = IdentityFacetValueNationalCurrency(
    national_currency=IdentityCurrencyRole(role="observationAbout")
)
_WEO = "dc/base/IMF_WorldEconomicOutlook"


def _weo_facet(unit: str, *, facet_id: str) -> dict:
    return {
        "earliestDate": "2020",
        "latestDate": "2022",
        "obsCount": 3,
        "dates": ["2020", "2021", "2022"],
        "values": [1.0, 2.0, 3.0],
        "provenanceId": _WEO,
        "unit": unit,
        "facetId": facet_id,
    }


# WEO publishes GDP in US dollars everywhere and in national currency where it has one; no currency
# names World.
_WEO_GDP_OBS = {
    f"{GDP_SV_DCID}|country/KEN": [
        _weo_facet("CurrencyUSD", facet_id="weo-usd"),
        _weo_facet("CurrencyKES", facet_id="weo-kes"),
    ],
    f"{GDP_SV_DCID}|country/USA": [_weo_facet("CurrencyUSD", facet_id="weo-usd")],
    f"{GDP_SV_DCID}|country/PAN": [_weo_facet("CurrencyUSD", facet_id="weo-usd")],
    f"{GDP_SV_DCID}|Earth": [_weo_facet("CurrencyUSD", facet_id="weo-usd")],
}
_NATIONAL_CURRENCIES = {"country/KEN": "KES", "country/USA": "USD", "country/PAN": "PAB"}


def _resubmit_national_currency(places: list[str]):
    from types import MappingProxyType

    from dfo_apis.search.retrieval.units.conversion_catalogue import (
        ConversionCatalogue,
        bound_conversion_catalogue,
    )

    entities = [subject_entity(place) for place in places]
    inp = DefinitionPayload(
        identity=edited_identity(
            GDP_SHAPE,
            [
                _unbound_slot("how", "activitySource", "activity source"),
                *where_slots_for(entities),
            ],
            entities=entities,
            facets={"unit": _NATIONAL_CURRENCY},
        ),
    )
    graph = FakeGraph(obs=_WEO_GDP_OBS)
    catalogue = ConversionCatalogue(
        recipes=MappingProxyType({}),
        tables=MappingProxyType({}),
        national_currencies=MappingProxyType(_NATIONAL_CURRENCIES),
        default_base_year=2024,
    )
    with bound_conversion_catalogue(catalogue):
        return resolve_definition(
            identity_version="spec1",
            inp=inp,
            graph=graph,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=walk_options(graph, EngineOptions(include_observations=True)),
        )


def _served_units(region) -> dict[str, set[str | None]]:
    (plan,) = region.served_plans
    served: dict[str, set[str | None]] = {}
    for series in plan.served:
        ((_role, place),) = series.role_tuple
        served.setdefault(place, set()).update(f.unit for f in series.group)
    return served


class TestNationalCurrencyServedByPlace:
    @pytest.mark.parametrize(
        ("places", "served", "left_out"),
        [
            pytest.param(["country/KEN"], {"country/KEN": {"CurrencyKES"}}, set(), id="kenya"),
            pytest.param(["country/USA"], {"country/USA": {"CurrencyUSD"}}, set(), id="usa"),
            pytest.param(
                ["country/KEN", "country/USA"],
                {"country/KEN": {"CurrencyKES"}, "country/USA": {"CurrencyUSD"}},
                set(),
                id="kenya-and-usa",
            ),
            pytest.param(
                ["country/KEN", "Earth"],
                {"country/KEN": {"CurrencyKES"}},
                {"Earth"},
                id="kenya-and-world",
            ),
        ],
    )
    def test_each_place_serves_its_own_currency(self, places, served, left_out):
        region = _resubmit_national_currency(places)
        assert region.status == "definite"
        assert _served_units(region) == served
        assert set(region.specs[0].resolved.unserved_entities) == {
            ("observationAbout", place) for place in left_out
        }

    @pytest.mark.parametrize("place", ["Earth", "country/PAN"])
    def test_a_place_without_a_facet_in_its_own_currency_alone_refuses(self, place):
        with pytest.raises(EngineInputError) as exc_info:
            _resubmit_national_currency([place])
        assert exc_info.value.code == "facet_not_available"
        assert exc_info.value.pointer == "/input/identity/facets/unit"
        assert place in str(exc_info.value)


@pytest.mark.parametrize("second_source", [False, True], ids=["imf-only", "second-source-in-euros"])
def test_a_resubmitted_national_currency_serves_what_its_mint_serves(second_source):
    """A second source holding France's euro series alone outranks any one IMF facet, and the IMF
    still leads, since its facets together serve every place.
    """
    from types import MappingProxyType

    from dfo_apis.search.retrieval.units.conversion_catalogue import (
        ConversionCatalogue,
        bound_conversion_catalogue,
    )
    from dfo_data_tools.materialise.facets.candidates import FacetBinding, NationalCurrency
    from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
    from tests.data_tools.materialise._weo_recorded import (
        PLACES,
        preview,
        recorded_currencies,
        rows,
    )
    from tests.data_tools.materialise.facets.test_accept_national_currency import (
        with_a_second_source_in_euros,
    )

    facets_by_place, values = with_a_second_source_in_euros() if second_source else (None, None)
    minted = preview(
        PLACES,
        window=RequestedWindow(kind="all"),
        facet_bindings={
            "unit": FacetBinding(
                state="national_currency",
                national_currency=NationalCurrency(role="observationAbout"),
            )
        },
        facets_by_place=facets_by_place,
        values=values,
    )
    minted_units: dict[str, set[str | None]] = {}
    for row in rows(minted):
        minted_units.setdefault(str(row["observationAbout"]), set()).add(str(row["unit"]))

    from tests.data_tools.materialise._weo_recorded import recorded_facets

    held = facets_by_place if facets_by_place is not None else recorded_facets()
    graph = FakeGraph(
        obs={
            f"{GDP_SV_DCID}|{place}": [
                {
                    "earliestDate": f.earliest_date,
                    "latestDate": f.latest_date,
                    "obsCount": f.obs_count,
                    "provenanceId": f.provenance_id,
                    "measurementMethod": f.measurement_method,
                    "unit": f.unit,
                    "facetId": f.facet_id,
                }
                for f in facets
            ]
            for place, facets in held.items()
        }
    )
    entities = [subject_entity(place) for place in PLACES]
    inp = DefinitionPayload(
        identity=edited_identity(
            GDP_SHAPE,
            [
                _unbound_slot("how", "activitySource", "activity source"),
                *where_slots_for(entities),
            ],
            entities=entities,
            facets={"unit": _NATIONAL_CURRENCY},
        ),
    )
    catalogue = ConversionCatalogue(
        recipes=MappingProxyType({}),
        tables=MappingProxyType({}),
        national_currencies=MappingProxyType(
            {
                place: unit.removeprefix("Currency")
                for place, (unit,) in recorded_currencies().items()
            }
        ),
        default_base_year=2024,
    )
    with bound_conversion_catalogue(catalogue):
        region = resolve_definition(
            identity_version="spec1",
            inp=inp,
            graph=graph,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=walk_options(graph, EngineOptions(include_observations=True)),
        )

    assert region.specs[0].definition.identity.facets == {"unit": _NATIONAL_CURRENCY}
    assert _served_units(region) == minted_units
    (plan,) = region.served_plans
    assert {f.provenance_id for s in plan.served for f in s.group} == {
        row["provenance"] for row in rows(minted)
    }


def _resubmit_unit(binding, places: list[str], *, obs: dict | None = None, graph=None):
    entities = [subject_entity(place) for place in places]
    inp = DefinitionPayload(
        identity=edited_identity(
            GDP_SHAPE,
            [
                _unbound_slot("how", "activitySource", "activity source"),
                *where_slots_for(entities),
            ],
            entities=entities,
            facets={"unit": binding},
        ),
    )
    graph = graph if graph is not None else FakeGraph(obs=_WEO_GDP_OBS if obs is None else obs)
    return resolve_definition(
        identity_version="spec1",
        inp=inp,
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph, EngineOptions(include_observations=True)),
    )


@pytest.mark.parametrize(
    "binding",
    [
        IdentityBindingValue(ref="CurrencyUSD"),
        IdentityBindingSet(refs=["CurrencyKES", "CurrencyUSD"]),
    ],
    ids=["unit", "set-of-units"],
)
def test_a_literal_unit_resubmit_reads_its_members_held_to_the_bound_units(monkeypatch, binding):
    from contextlib import contextmanager

    from search.engine.region import definition_phases

    held = definition_phases.identity_unit_held_reads
    records = []

    @contextmanager
    def _recording(facets, *, members):
        with held(facets, members=members) as emptied:
            records.append(emptied)
            yield emptied

    monkeypatch.setattr(definition_phases, "identity_unit_held_reads", _recording)
    obs = {
        **_WEO_GDP_OBS,
        f"{GDP_SV_DCID}|country/GHA": [_weo_facet("CurrencyGHS", facet_id="weo-ghs")],
    }

    region = _resubmit_unit(binding, ["country/KEN", "country/GHA"], obs=obs)

    assert region.status == "definite"
    served = _served_units(region)
    assert set(served) == {"country/KEN"}
    assert served["country/KEN"] <= {"CurrencyKES", "CurrencyUSD"}
    (record,) = records
    assert record is not None
    assert record.pairs() == ((GDP_SV_DCID, "country/GHA"),)


@pytest.mark.parametrize(
    "places", [["country/KEN"], ["country/KEN", "country/FRA"]], ids=["held", "beside-no-data"]
)
def test_a_literal_unit_no_place_holds_refuses_naming_the_units_held(places):
    with pytest.raises(EngineInputError) as exc_info:
        _resubmit_unit(IdentityBindingValue(ref="CurrencyEUR"), places)

    refusal = exc_info.value
    assert (refusal.code, refusal.status, refusal.pointer) == (
        "facet_not_available",
        422,
        "/input/identity/facets/unit",
    )
    assert {alternative.ref for alternative in refusal.alternatives or ()} == {
        "CurrencyKES",
        "CurrencyUSD",
    }


def test_a_national_currency_on_another_role_refuses_before_any_read():
    other_role = IdentityFacetValueNationalCurrency(
        national_currency=IdentityCurrencyRole(role="destination")
    )

    with pytest.raises(EngineInputError) as exc_info:
        _resubmit_unit(other_role, ["country/KEN"], graph=FakeGraph(raise_on_call=True))

    assert (exc_info.value.code, exc_info.value.status, exc_info.value.pointer) == (
        "facet_binding_unsupported",
        422,
        "/input/identity/facets/unit",
    )


@pytest.mark.parametrize(
    ("pairs", "places", "refused"),
    [
        ([("GDP", "country/KEN"), ("GDP", "country/USA")], ["country/KEN", "country/USA"], True),
        ([("GDP", "country/KEN")], ["country/KEN", "country/USA"], False),
        ([("Growth", "country/KEN")], ["country/KEN"], False),
        ([("GDP", "country/KEN")], [], False),
    ],
    ids=["every-read-place", "one-place-kept", "another-variable", "no-place"],
)
def test_an_emptied_unit_refuses_only_when_it_emptied_every_place_read_for_a_member(
    pairs, places, refused
):
    from dfo_data_tools.indexes.binding.catalogue import UnitEmptied
    from search.engine.region.definition_request import emptied_unit_refusal

    emptied = UnitEmptied()
    for stat_var, place in pairs:
        emptied.add(stat_var, place)

    refusal = emptied_unit_refusal(places, ["GDP"], emptied)

    assert (refusal is not None) == refused
    if refused:
        assert refusal is not None
        assert (refusal.code, refusal.pointer) == ("facet_not_available", "/input/facets/unit")
