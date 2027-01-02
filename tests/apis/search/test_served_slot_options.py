"""Each option count is the rows, one per series and year, that a resubmit binding that option would
download.
"""

from __future__ import annotations

import functools
from dataclasses import replace

import pytest

from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft, identity_shape_for
from dfo_apis.search.families.values.measure_election import (
    OptionServedFact,
    SeriesRows,
    ServedRows,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.spec.options import (
    SlotOption,
    SlotOptions,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.definition import (
    SpecDefinition,
)
from dfo_apis.search.models.terms.grammar import (
    BindingUnbound,
    BindingValue,
    GraphRef,
    RequestedWindow,
    Slot,
    SlotKey,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityBindingValue,
    IdentityFacetBinding,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    RecipeTables,
    bound_conversion_catalogue,
)
from dfo_data_tools.indexes.binding.release import bound_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.facets.candidates import unit_currency_code
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine.region import option_coverage
from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.option_coverage import (
    _build_and_enrich_entity_options,
    _maybe_build_facet_options,
    _maybe_enrich_slot_options,
    count_slot_options,
)
from search.engine.region.state import EngineOptions
from search.engine.same_shape import collapse_same_shape
from search.engine.spec_build import RoleAxisFactInput
from tests.apis.search.support._axis_doubles import axis_confirming_reader
from tests.apis.search.support._base_identity import (
    destination_entity,
    make_base,
    make_identity,
    origin_entity,
    subject_entity,
)
from tests.apis.search.support._builders import value_slot as _value_slot
from tests.apis.search.support._conjoin_fixtures import region_result
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    MATERIALISE_BASE_URL,
    materialise_double_from_obs,
    walk_options,
    with_member_arcs,
)
from tests.apis.search.test_conjoin_measure_merge import recipient_only_shape, where_bound_spec
from tests.apis.search.test_resubmit_alternative_measure_round_trip import arcs_for_row
from tests.data_tools.materialise._rate_table_support import (
    CONVERTIBLE_STAT_VAR_ARCS,
    RateTableServer,
    conversion_arcs,
    recipe_table_bodies,
)
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.data_tools.release.support import origin_release
from tests.fixtures import FakeGraph, _load_json
from tests.fixtures.provenance import index_provenance

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_DEU = "country/DEU"
_FRA = "country/FRA"
_GTM = "country/GTM"
_ROLE_NAMES = RoleNames(donor="financingProvider", recipient="financingRecipient")

_MODALITY = "crsCooperationModality"
_PURPOSE = "crsPurpose"
_FINANCE = "crsTypeOfFinance"
_FLOW = "crsTypeOfFlow"
_ODA = "CRSTypeOfFlow10"
_OOF = "CRSTypeOfFlow21"
_SECTOR_BUDGET_SUPPORT = "CRSCooperationModalityA02"


def _member(population: str = "FinancialFlow", **values: str) -> str:
    rows = [
        row
        for row in get_index().statvars
        if row.population_type == population
        and row.measured_property == "amount"
        and row.measurement_qualifier == "Nominal"
        and all(row.constraint_properties.get(p) == v for p, v in values.items())
        and set(row.constraint_properties) == set(values)
    ]
    assert len(rows) == 1, (values, [row.dcid for row in rows])
    return rows[0].dcid


def _gross(modality: str, purpose: str, flow: str = _ODA) -> str:
    return _member(
        **{
            _MODALITY: modality,
            _PURPOSE: purpose,
            _FINANCE: "CRSTypeOfFinance110",
            _FLOW: flow,
            "financialFlowType": "Disbursement",
            "nettingBasis": "Gross",
        }
    )


# No sector budget support.
_PROJECT_EDUCATION = _gross("CRSCooperationModalityC01", "CRSPurposeCode11110")
_PROJECT_HEALTH = _gross("CRSCooperationModalityC01", "CRSPurposeCode12220")
_TA_EDUCATION = _gross("CRSCooperationModalityD02", "CRSPurposeCode11110")
# Served only with the flow left open.
_OOF_EDUCATION = _gross("CRSCooperationModalityC01", "CRSPurposeCode11110", flow=_OOF)
# France only, so no answer from Germany serves it.
_FRENCH_BUDGET_SUPPORT = _gross(_SECTOR_BUDGET_SUPPORT, "CRSPurposeCode11110")
_COMMITMENT = _member(
    "FinancialObligation",
    **{
        _MODALITY: "CRSCooperationModalityC01",
        _PURPOSE: "CRSPurposeCode11110",
        _FINANCE: "CRSTypeOfFinance110",
        _FLOW: _ODA,
        "financialObligationType": "Commitment",
    },
)
_CRS_PROVENANCE = index_provenance(_PROJECT_EDUCATION)

_ROWS = [
    (_PROJECT_EDUCATION, "crs", _DEU, _GTM, [2019, 2020]),
    (_PROJECT_HEALTH, "crs", _DEU, _GTM, [2020]),
    (_TA_EDUCATION, "crs", _DEU, _GTM, [2021]),
    (_OOF_EDUCATION, "crs", _DEU, _GTM, [2021]),
    (_FRENCH_BUDGET_SUPPORT, "crs", _FRA, _GTM, [2021]),
    (_COMMITMENT, "crs", _DEU, _GTM, [2020]),
]


# Germany's deflator lacks 2019, so a constant-price request leaves out its 2019 rows.
_RATES = {
    "CurrencyUSD": dict.fromkeys(range(2019, 2022), 1.0),
    "CurrencyEUR": dict.fromkeys(range(2019, 2022), 0.9),
}
_DEFLATORS = {
    _DEU: dict.fromkeys((2020, 2021), 100.0),
    _FRA: dict.fromkeys(range(2019, 2022), 100.0),
}
_RATE_BODIES = recipe_table_bodies("ConversionRecipeDAC", rates=_RATES, deflators=_DEFLATORS)
_CATALOGUE = ConversionCatalogue(
    recipes={_CRS_PROVENANCE: "ConversionRecipeDAC"},
    tables={
        "ConversionRecipeDAC": RecipeTables(
            rate_years={
                unit_currency_code(dcid) or dcid: frozenset(years) for dcid, years in _RATES.items()
            },
            deflator_years={dcid: frozenset(years) for dcid, years in _DEFLATORS.items()},
            base_year_min=2019,
            base_year_max=2021,
        )
    },
    national_currencies={},
    default_base_year=2021,
    entity_names={_DEU: "Germany", _FRA: "France"},
)


def _slot(prop: str, value: str | None) -> Slot:
    key = SlotKey(axis="how", property=GraphRef(ref=prop, label=prop), label=prop)
    if value is None:
        return Slot(key=key, binding=BindingUnbound())
    return Slot(
        key=key,
        binding=BindingValue(
            value=SlotValue(ref=GraphRef(ref=value, label=value), value_kind="enum_value")
        ),
    )


def _resubmit(monkeypatch: pytest.MonkeyPatch, **bound: str) -> Spec:
    region = _crs_region(monkeypatch, bound=bound)
    assert region.status == "definite", region.no_data_reason
    return region.specs[0]


def _collapse(regions, coverage: CoverageIndex):
    return collapse_same_shape(
        regions,
        identity_version="spec1",
        facet_options_for=functools.partial(
            _maybe_build_facet_options, graph=FakeGraph(), coverage=coverage, deadline=None
        ),
    )


_CRS_SLOTS: dict[str, str | None] = {
    _MODALITY: None,
    _PURPOSE: None,
    _FINANCE: None,
    _FLOW: _ODA,
    "financialFlowType": "Disbursement",
    "nettingBasis": "Gross",
}


@functools.cache
def _index_member_nodes() -> dict[str, dict]:
    """Every indexed `StatVar` has a node, as on the live graph, so none drops as
    `members_absent_from_graph`.
    """
    return {
        row.dcid: {"label": row.dcid, "type": "StatisticalVariable", "arcs": arcs_for_row(row)}
        for row in get_index().statvars
    }


def _crs_region(
    monkeypatch: pytest.MonkeyPatch,
    *,
    bound: dict[str, str],
    slots: dict[str, str | None] = _CRS_SLOTS,
    origins: tuple[str, ...] = (_DEU,),
    rows: list = _ROWS,
    coverage: CoverageIndex | None = None,
    window: RequestedWindow | None = None,
    facets: dict[str, IdentityFacetBinding] | None = None,
    facet_metadata: dict[str, FacetMetadata] | None = None,
    definition: SpecDefinition | None = None,
    catalogue: ConversionCatalogue = _CATALOGUE,
):
    """`coverage`, when given, is shared by a request's answers. `definition` is posted in place of
    the edit, as a client posts a measure alternative.
    """
    shape = identity_shape_for(
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
    )
    entities = [*(origin_entity(o) for o in origins), destination_entity(_GTM)]

    def identity_for(slot_values: dict[str, str]):
        values = {**slots, **slot_values}
        return make_base(
            shape,
            [_slot(prop, value) for prop, value in values.items()],
            entities=entities,
            requested_window=window,
        )

    _edited_id, edited = identity_for(bound)
    if facets:
        edited = edited.model_copy(update={"facets": facets})
    members = list(dict.fromkeys(row[0] for row in rows))
    nodes = dict(_index_member_nodes())
    nodes |= {o: {"label": o, "type": "Country"} for o in origins}
    nodes |= {_GTM: {"label": "Guatemala", "type": "Country"}}
    conversion = conversion_arcs(
        recipe_id="ConversionRecipeDAC",
        provenance_id=_CRS_PROVENANCE,
        currencies=["CurrencyUSD", "CurrencyEUR"],
    )
    nodes |= {
        dcid: {
            "label": dcid,
            "arcs": {
                prop: {
                    "nodes": [
                        {"value": v} if prop == "lastDataRefreshDate" else {"dcid": v}
                        for v in values
                    ]
                }
                for prop, values in arcs.items()
            },
        }
        for dcid, arcs in conversion.items()
    }
    graph = FakeGraph(nodes=nodes, obs={})
    if coverage is None:
        coverage = patch_coverage(
            monkeypatch,
            rows,
            role_names=dict.fromkeys(members, _ROLE_NAMES),
            facet_metadata=facet_metadata,
        )
    converts = isinstance((facets or {}).get("unit"), IdentityFacetValueRequest)
    with bound_conversion_catalogue(catalogue if converts else None):
        return resolve_definition(
            identity_version="spec1",
            inp=DefinitionPayload(
                identity=definition.identity if definition is not None else edited
            ),
            graph=graph,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=FakeCoverageService(coverage).snapshot(),
            options=walk_options(
                graph,
                EngineOptions(
                    materialise_graph=with_member_arcs(
                        axis_confirming_reader(
                            *members,
                            graph=graph,
                            inner=FakeGraphReader(
                                arcs={
                                    **dict.fromkeys(members, CONVERTIBLE_STAT_VAR_ARCS),
                                    **conversion,
                                }
                            ),
                        ),
                        graph,
                    ),
                    materialise_sdmx=RateTableServer(_RATE_BODIES).client(
                        base_url=MATERIALISE_BASE_URL
                    )
                    if converts
                    else None,
                    rate_cache=RateTableCache() if converts else None,
                ),
            ),
        )


def _slot_menu(spec: Spec, prop: str) -> SlotOptions:
    return next(
        so for so in spec.resolved.slot_options if so.key.property and so.key.property.ref == prop
    )


def _menu(spec: Spec, prop: str) -> dict[str, int | None]:
    menu = _slot_menu(spec, prop)
    return {o.value.ref.ref: o.served_rows for o in menu.options if o.value.ref is not None}


def _alternatives(spec: Spec) -> dict[str, int | None]:
    return {alt.label: alt.served_rows for alt in spec.resolved.alternative_measures or []}


def _served(**rows: int) -> dict[tuple[str, str], SeriesRows]:
    return {(sv, f"{_GTM}|{_DEU}"): SeriesRows(rows=n, exact=True) for sv, n in rows.items()}


def test_an_unbound_role_bearing_menu_lists_only_the_options_the_answer_serves(monkeypatch):
    """Sector budget support has only a French series, so it is absent."""
    spec = _resubmit(monkeypatch)

    modality = _menu(spec, _MODALITY)
    assert modality == {
        "CRSCooperationModalityC": 3,
        "CRSCooperationModalityC01": 3,
        "CRSCooperationModalityD": 1,
        "CRSCooperationModalityD02": 1,
    }
    assert _SECTOR_BUDGET_SUPPORT not in modality
    menu = _slot_menu(spec, _MODALITY)
    assert all(o.served_rows_exact for o in menu.options)
    roots = sum(o.served_rows or 0 for o in menu.options if o.relation == "root")
    assert spec.resolved.download is not None
    assert roots == spec.resolved.download.rows == 4


def test_a_latest_menu_counts_each_pick_in_the_year_its_own_members_elect(monkeypatch):
    """Under `latest` each pick elects a year again over its own members: technical assistance runs
    to 2021, project-type to 2020.
    """
    latest = "latest"
    [spec] = _crs_region(monkeypatch, bound={}, window=latest).specs

    modality = _menu(spec, _MODALITY)
    assert modality == {
        "CRSCooperationModalityC": 2,
        "CRSCooperationModalityC01": 2,
        "CRSCooperationModalityD": 1,
        "CRSCooperationModalityD02": 1,
    }
    for prop, menu in ((_MODALITY, modality), (_PURPOSE, _menu(spec, _PURPOSE))):
        for value, rows in menu.items():
            [pick] = _crs_region(monkeypatch, bound={prop: value}, window=latest).specs
            assert pick.resolved.download is not None
            assert (value, pick.resolved.download.rows) == (value, rows)


def test_an_unbound_hierarchical_menu_counts_each_level_through_its_descendants(monkeypatch):
    spec = _resubmit(monkeypatch)

    assert _menu(spec, _PURPOSE) == {
        "CRSPurposeCode100": 4,
        "CRSPurposeCode110": 3,
        "CRSPurposeCode120": 1,
    }


def test_a_bound_slot_counts_its_options_with_itself_left_open(monkeypatch):
    """A bound purpose counts its parent over every purpose."""
    spec = _resubmit(monkeypatch)
    assert _menu(spec, _FLOW) == {_ODA: 4, _OOF: 1}

    education = _resubmit(monkeypatch, crsPurpose="CRSPurposeCode110")
    assert _menu(education, _PURPOSE) == {"CRSPurposeCode111": 3, "CRSPurposeCode100": 4}


def test_measure_alternatives_count_the_rows_their_resubmit_would_serve(monkeypatch):
    family_rows = option_coverage._family_rows
    counted: list[ServedRows | None] = []

    def refuse(self, **_fields: object) -> None:
        raise AssertionError("an alternative's count builds an observation group")

    def without_groups(*args) -> ServedRows | None:
        with monkeypatch.context() as patch:
            patch.setattr(SeriesRows, "__init__", refuse)
            counted.append(family_rows(*args))
        return counted[-1]

    monkeypatch.setattr(option_coverage, "_family_rows", without_groups)
    spec = _resubmit(monkeypatch)

    assert sorted(found.rows for found in counted if found is not None) == [0, 1]

    assert _alternatives(spec) == {"commitments": 1}
    assert [alt.served_rows_exact for alt in spec.resolved.alternative_measures or []] == [True]


def _options(prop: str, *dcids: str, relation=None) -> SlotOptions:
    return SlotOptions(
        key=SlotKey(axis="how", property=GraphRef(ref=prop, label=prop), label=prop),
        options=[
            SlotOption(
                value=SlotValue(ref=GraphRef(ref=d, label=d), value_kind="enum_value"),
                relation=relation,
            )
            for d in dcids
        ],
        truncated=False,
        source="observed",
    )


def test_a_bound_slots_current_value_stays_when_it_counts_none():
    """The current value is the reader's binding, so it stays on the menu with no series."""
    fact = OptionServedFact(property=_FLOW, served={_OOF: _served(sv1=1)})
    [menu] = count_slot_options([_options(_FLOW, _ODA, _OOF, "CRSTypeOfFlow30")], [fact], [])
    assert {o.value.ref.ref: o.served_rows for o in menu.options} == {_OOF: 1}

    [menu] = count_slot_options(
        [_options(_FLOW, _ODA, _OOF, "CRSTypeOfFlow30")], [fact], [_slot(_FLOW, _ODA)]
    )
    assert {o.value.ref.ref: o.served_rows for o in menu.options} == {_ODA: 0, _OOF: 1}


def _gender_options(*genders: str) -> SlotOptions:
    return _options("gender", *genders)


def _probed_menus(monkeypatch, slot_options, bindings, probed: list) -> dict[str, list]:
    def probe(*, slot_options, pick_members, **_kwargs):
        probed.extend(so.key.property.ref for so in slot_options)
        return [
            so.model_copy(
                update={
                    "options": [
                        o.model_copy(
                            update={
                                "served_rows": _PROBED[o.value.ref.ref]
                                if pick_members[so.key.property.ref][o.value.ref.ref] is not None
                                else None
                            }
                        )
                        for o in so.options
                    ]
                }
            )
            for so in slot_options
        ]

    monkeypatch.setattr("search.engine.region.option_coverage.standard_option_coverage", probe)
    shape = ShapeDraft(
        shape_id="s",
        label="s",
        pop_type_dcid="Person",
        meas_prop_dcid="unemploymentRate",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(SlotKeyDraft(axis="how", property_dcid="gender", label="gender"),),
        sv_arc_facts={f"Unemployment_{g}": _gender_arcs(g) for g in _PROBED},
    )
    menus, _warning = _maybe_enrich_slot_options(
        shape,
        bindings,
        slot_options,
        identity_version="spec1",
        entities={"observationAbout": ["country/KEN"]},
        date_request=None,
        graph=FakeGraph(),
        materialise_graph=None,
        include_option_coverage=True,
        facets_pinned=False,
        open_axes=frozenset(),
    )
    return {
        ev.key.property.ref: [(o.value.ref.ref, o.served_rows) for o in ev.options] for ev in menus
    }


def _gender_arcs(gender: str) -> dict:
    return {
        "populationType": {"nodes": [{"dcid": "Person"}]},
        "measuredProperty": {"nodes": [{"dcid": "unemploymentRate"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "constraintProperties": {"nodes": [{"dcid": "gender"}]},
        "gender": {"nodes": [{"dcid": gender}]},
    }


_PROBED = {"Male": 2, "Female": 0, "Other": 1}


def test_counted_menus_stay_without_reprobing_them(monkeypatch):
    counted = count_slot_options(
        [_gender_options("Male", "Female", "Other")],
        [OptionServedFact(property="gender", served={"Male": _served(sv1=1, sv2=1)})],
        [],
    )
    probed: list[str] = []
    menus = _probed_menus(monkeypatch, counted, [], probed)

    assert probed == []
    assert menus == {"gender": [("Male", 2)]}


def test_an_uncounted_bound_menu_is_counted_from_the_probe(monkeypatch):
    bindings = [
        SlotBindingDraft(axis="how", property_dcid="gender", kind="value", value_dcids=["Female"])
    ]
    probed: list[str] = []
    menus = _probed_menus(
        monkeypatch, [_gender_options("Male", "Female", "Other")], bindings, probed
    )

    assert probed == ["gender"]
    assert menus == {"gender": [("Male", 2), ("Female", 0), ("Other", 1)]}

    probed.clear()
    menus = _probed_menus(monkeypatch, [_gender_options("Male", "Female", "Other")], [], probed)
    assert menus == {"gender": [("Male", 2), ("Other", 1)]}


def test_a_merged_menu_counts_a_series_two_members_serve_once():
    """Both serve `sv_shared` in overlapping years, so the menu ORs the years: three rows, where
    summing states four.
    """

    def years(*held: int) -> dict[tuple[str, str], SeriesRows]:
        bits = sum(1 << (year - 2000) for year in held)
        return {("sv_shared", "x"): SeriesRows(rows=len(held), exact=True, years=bits)}

    def region(recipient: str, served: dict, index: int):
        fact = OptionServedFact(property=_PURPOSE, served=served)
        [menu] = count_slot_options(
            [_options(_PURPOSE, "CRSPurposeCode110", "CRSPurposeCode120")], [fact], []
        )
        spec = where_bound_spec(recipient_only_shape(), recipient, "sv_shared")
        spec = spec.model_copy(
            update={"resolved": spec.resolved.model_copy(update={"slot_options": [menu]})}
        )
        return replace(
            region_result(spec, f"aid to {recipient}", earliest_index=index),
            option_axis_facts=(fact,),
        )

    kenya = region("country/KEN", {"CRSPurposeCode110": years(2019, 2020)}, 0)
    ethiopia = region(
        "country/ETH",
        {"CRSPurposeCode110": years(2020, 2021), "CRSPurposeCode120": _served(sv_health=1)},
        1,
    )

    [merged], _residual = collapse_same_shape([kenya, ethiopia], identity_version="spec1")

    assert _menu(merged.spec, _PURPOSE) == {"CRSPurposeCode110": 3, "CRSPurposeCode120": 1}


# No fixture index row, so the mint's graph walk decides this family.
_DS_TOTAL = "Amount_FinancialFlow_ServicingPayment_Nominal"
_DS_OFFICIAL = "Amount_FinancialFlow_ServicingPayment_IDSCreditorTypeOFFT_Nominal"
_DS_PRIVATE = "Amount_FinancialFlow_ServicingPayment_IDSCreditorTypePRVT_Nominal"
_DS_OFFICIAL_GG = (
    "Amount_FinancialFlow_ServicingPayment_IDSCreditorTypeOFFT_IDSDebtorTypeGG_Nominal"
)
_DS_CONSTRAINTS = {
    _DS_TOTAL: {},
    _DS_OFFICIAL: {"idsCreditorType": "IDSCreditorTypeOFFT"},
    _DS_PRIVATE: {"idsCreditorType": "IDSCreditorTypePRVT"},
    _DS_OFFICIAL_GG: {"idsCreditorType": "IDSCreditorTypeOFFT", "idsDebtorType": "IDSDebtorTypeGG"},
}
_DS_PROPS = ("financialFlowType", "idsCreditorType", "idsDebtorType")
# The private series has no row from Germany to Guatemala.
_DS_ROWS = [
    (_DS_TOTAL, "ids", _DEU, _GTM, [2020, 2021]),
    (_DS_OFFICIAL, "ids", _DEU, _GTM, [2020]),
    (_DS_OFFICIAL_GG, "ids", _DEU, _GTM, [2021]),
    (_DS_PRIVATE, "ids", _FRA, _GTM, [2021]),
]


def _ds_arcs(dcid: str) -> dict:
    constraints = {"financialFlowType": "ServicingPayment", **_DS_CONSTRAINTS[dcid]}
    return {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": dcid}]},
        "populationType": {"nodes": [{"dcid": "FinancialFlow"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "measurementQualifier": {"nodes": [{"dcid": "Nominal"}]},
        "constraintProperties": {"nodes": [{"dcid": p} for p in constraints]},
        "observationProperties": {
            "nodes": [{"dcid": _ROLE_NAMES.donor}, {"dcid": _ROLE_NAMES.recipient}]
        },
        **{p: {"nodes": [{"dcid": v}]} for p, v in constraints.items()},
    }


def _debt_resubmit(monkeypatch: pytest.MonkeyPatch, *, rows: list = _DS_ROWS, **bound: str):
    shape = identity_shape_for(
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
    )
    entities = [origin_entity(_DEU), destination_entity(_GTM)]
    values = {"financialFlowType": "ServicingPayment", **bound}
    _edited_id, identity = make_base(
        shape, [_slot(p, values.get(p)) for p in _DS_PROPS], entities=entities
    )
    nodes = {
        dcid: {"label": dcid, "type": "StatisticalVariable", "arcs": _ds_arcs(dcid)}
        for dcid in _DS_CONSTRAINTS
    }
    nodes |= {_DEU: {"label": "Germany", "type": "Country"}}
    nodes |= {_GTM: {"label": "Guatemala", "type": "Country"}}
    nodes |= {
        code: {"label": code, "type": "Thing"}
        for constraints in _DS_CONSTRAINTS.values()
        for code in constraints.values()
    }
    graph = FakeGraph(nodes=nodes, obs={})
    coverage = patch_coverage(
        monkeypatch, rows, role_names=dict.fromkeys(_DS_CONSTRAINTS, _ROLE_NAMES)
    )
    release = origin_release({dcid: _ds_arcs(dcid) for dcid in _DS_CONSTRAINTS})
    with bound_release(release):
        return resolve_definition(
            identity_version="spec1",
            inp=DefinitionPayload(
                identity=identity,
            ),
            graph=graph,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=FakeCoverageService(coverage).snapshot(),
            options=walk_options(
                graph,
                EngineOptions(
                    materialise_graph=with_member_arcs(
                        axis_confirming_reader(*_DS_CONSTRAINTS, graph=graph), graph
                    )
                ),
            ),
        )


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "unlisted_index",
)
def test_a_walked_family_serving_its_total_counts_the_parts_a_pick_would_serve(monkeypatch):
    """The general-government part is reduced under the official series; private creditors have no
    row from Germany.
    """
    region = _debt_resubmit(monkeypatch)
    assert region.status == "definite", region.no_data_reason
    spec = region.specs[0]
    assert [sv.ref.ref for sv in spec.resolved.members] == [_DS_TOTAL]

    assert _menu(spec, "idsCreditorType") == {"IDSCreditorTypeOFFT": 1}
    assert _menu(spec, "idsDebtorType") == {"IDSDebtorTypeGG": 1}


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "unlisted_index",
)
def test_a_menu_whose_picks_read_only_members_without_rows_is_dropped(monkeypatch):
    """The family has no total, so every creditor pick reads members Germany does not report."""
    government = "DebtService_GG"
    monkeypatch.delitem(_DS_CONSTRAINTS, _DS_TOTAL)
    monkeypatch.setitem(_DS_CONSTRAINTS, government, {"idsDebtorType": "IDSDebtorTypeGG"})
    rows = [(government, "ids", _DEU, _GTM, [2021]), (_DS_OFFICIAL, "ids", _FRA, _GTM, [2021])]

    region = _debt_resubmit(monkeypatch, rows=rows)

    assert region.status == "definite", region.no_data_reason
    (spec,) = region.specs
    assert [sv.ref.ref for sv in spec.resolved.members] == [government]
    assert _menu(spec, "idsDebtorType") == {"IDSDebtorTypeGG": 1}
    assert "idsCreditorType" not in {
        so.key.property.ref for so in spec.resolved.slot_options if so.key.property is not None
    }
    pick = _debt_resubmit(monkeypatch, rows=rows, idsCreditorType="IDSCreditorTypeOFFT")
    assert pick.status == "no_data"


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "unlisted_index",
)
@pytest.mark.parametrize(
    ("bound", "served"),
    [
        ({"idsCreditorType": "IDSCreditorTypeOFFT"}, [_DS_OFFICIAL]),
        ({"idsDebtorType": "IDSDebtorTypeGG"}, [_DS_OFFICIAL_GG]),
    ],
)
def test_a_pick_elects_the_edited_family(monkeypatch, bound, served):
    region = _debt_resubmit(monkeypatch, **bound)

    assert region.status == "definite", region.no_data_reason
    assert [sv.ref.ref for sv in region.specs[0].resolved.members] == served


_TWO_DONOR_ROWS = [
    (_PROJECT_EDUCATION, "crs", _DEU, _GTM, [2019, 2020]),
    (_PROJECT_EDUCATION, "crs", _FRA, _GTM, [2020]),
    (_PROJECT_HEALTH, "crs", _DEU, _GTM, [2020]),
    (_COMMITMENT, "crs", _DEU, _GTM, [2020]),
    (_COMMITMENT, "crs", _FRA, _GTM, [2021]),
]


def test_a_menu_counts_each_statvar_once_per_donor_it_is_served_from(monkeypatch):
    """The education member is served once per donor, so counting `StatVar`s would undercount."""
    region = _crs_region(monkeypatch, bound={}, origins=(_DEU, _FRA), rows=_TWO_DONOR_ROWS)
    assert region.status == "definite", region.no_data_reason
    spec = region.specs[0]

    assert spec.resolved.download is not None
    assert (spec.resolved.download.series, spec.resolved.download.rows) == (3, 4)
    assert _menu(spec, _MODALITY) == {
        "CRSCooperationModalityC": 4,
        "CRSCooperationModalityC01": 4,
    }
    assert _menu(spec, _PURPOSE)["CRSPurposeCode110"] == 3
    assert _alternatives(spec) == {"commitments": 2}


def test_an_edit_the_index_decides_elects_the_index_family():
    from types import SimpleNamespace

    from search.engine.region.definition_reread import _elected_members

    shape = identity_shape_for(
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
    )
    values = {_FLOW: _OOF, "financialFlowType": "Disbursement", "nettingBasis": "Gross"}
    slots = [
        _slot(prop, values.get(prop))
        for prop in (_MODALITY, _PURPOSE, _FINANCE, _FLOW, "financialFlowType", "nettingBasis")
    ]
    _spec_id, identity = make_base(
        shape, slots, entities=[origin_entity(_DEU), destination_entity(_GTM)]
    )

    elected = _elected_members(SimpleNamespace(inp=SimpleNamespace(identity=identity)))

    assert _OOF_EDUCATION in elected
    assert _PROJECT_EDUCATION not in elected


def test_a_menu_counted_at_zero_for_every_option_is_left_uncounted(monkeypatch, caplog):
    """When coverage serves no member, as when facets lack metadata, menus stay uncounted under a
    warning.
    """
    monkeypatch.setattr(
        "search.engine.region.option_coverage.RoleServedFilter._served_in",
        lambda self, member_facts, family_year: {},
    )
    with caplog.at_level("WARNING", logger="search.engine.region.option_coverage"):
        spec = _resubmit(monkeypatch)

    assert set(_menu(spec, _MODALITY).values()) == {None}
    assert "no served series for any option of 'crsCooperationModality'" in caplog.text


_DAC2A_GROSS = "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType{}_Nominal"


def test_a_bound_root_whose_other_roots_serve_nothing_loses_its_menu(monkeypatch, caplog):
    """Only France reports the other aid types, so their zero counts are true and the menu is
    dropped without a warning.
    """
    rows = [
        (_DAC2A_GROSS.format("216"), "dac2a", _DEU, _GTM, [2021]),
        *(
            (_DAC2A_GROSS.format(code), "dac2a", _FRA, _GTM, [2021])
            for code in ("206", "207", "213")
        ),
    ]
    with caplog.at_level("WARNING", logger="search.engine.region.option_coverage"):
        region = _crs_region(
            monkeypatch,
            bound={},
            slots={
                "dac2aAidType": "DAC2aAidType216",
                "financialFlowType": "Disbursement",
                "nettingBasis": "Gross",
            },
            rows=rows,
        )

    assert region.status == "definite", region.no_data_reason
    (fact,) = (f for f in region.option_axis_facts if f.property == "dac2aAidType")
    assert {"DAC2aAidType206", "DAC2aAidType207", "DAC2aAidType213"} <= set(fact.served)
    assert not any(fact.served.values())
    assert "no served series" not in caplog.text
    menus = {so.key.property.ref for so in region.specs[0].resolved.slot_options}
    assert "dac2aAidType" not in menus


@pytest.mark.parametrize(
    ("picks", "served_members", "kept"),
    [
        pytest.param({_OOF: ["sv_oof"]}, {"sv_oof"}, True, id="an-option-is-served"),
        pytest.param({_OOF: ["sv_oof"]}, {"sv_total"}, False, id="only-the-total-is-served"),
        pytest.param({_OOF: []}, {"sv_oof"}, False, id="no-member-has-any-option"),
        pytest.param(
            {"CRSPurposeCode121": ["sv_121"], "CRSPurposeCode100": ["sv_110", "sv_120"]},
            {"sv_120"},
            True,
            id="bound-node-beside-its-parent",
        ),
        pytest.param(
            {"DAC2aAidType206": ["sv_206"], "DAC2aAidType213": ["sv_213"]},
            {"sv_216"},
            False,
            id="bound-root-beside-other-roots",
        ),
    ],
)
def test_only_a_zero_menu_with_a_served_option_stays_uncounted(picks, served_members, kept):
    """A zero menu is wrong only when a pick reads a variable the answer serves."""
    from search.engine.region.option_coverage import _contradicts_answer

    fact = OptionServedFact(property=_FLOW, served={value: {} for value in picks})

    assert _contradicts_answer(fact, picks, served_members, shape_id="aid") is kept


_INSTRUMENT = "idsInstrument"


def _instrument_pick(value: str, *roles: str):
    from dfo_apis.search.families.series.member_facts import IndexMemberFacts
    from dfo_data_tools.indexes.code_index.model.types import StatVarRow
    from search.engine.region.option_coverage import _IndexPick

    row = StatVarRow(
        dcid=f"Debt_{value}",
        population_type="FinancialFlow",
        measured_property="amount",
        stat_type="measuredValue",
        measurement_qualifier=None,
        measurement_denominator=None,
        observation_properties=roles,
        constraint_properties={_INSTRUMENT: value},
    )
    return _IndexPick(dataset="ids", members={row.dcid: IndexMemberFacts(row=row, dataset="ids")})


def _instrument_facts(monkeypatch, *, open_axes, answer_members, series):
    """The bonds pick elects a debtor-level total, the loans pick a by-creditor twin."""
    from typing import cast

    from dfo_apis.search.retrieval.plans.plan_kinds import PairPlan
    from search.engine.region.option_coverage import (
        PickServed,
        RoleServedFilter,
        option_axis_facts,
    )

    picks = {
        "Bonds": _instrument_pick("Bonds", "debtor"),
        "Loans": _instrument_pick("Loans", "creditor", "debtor"),
    }
    monkeypatch.setattr(
        "search.engine.region.option_coverage._index_option_picks",
        lambda query, prop, values: {value: picks[value] for value in values},
    )
    monkeypatch.setattr(
        "search.engine.region.option_coverage.RoleServedFilter.served_picks",
        lambda self, member_facts, picks: [
            PickServed({key: rows for sv in svs for key, rows in series(sv).items()}, None)
            for svs in picks
        ],
    )
    shape = ShapeDraft(
        shape_id="debt",
        label="debt",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(SlotKeyDraft(axis="what", property_dcid=_INSTRUMENT, label="instrument"),),
    )
    return option_axis_facts(
        shape,
        [],
        menus={_INSTRUMENT: ["Bonds", "Loans"]},
        plan=cast(PairPlan, object()),
        member_facts={},
        served_members=answer_members,
        served_filter=RoleServedFilter(
            probe_entities={"debtor": ["country/KEN"]},
            open_axes=open_axes,
            years="latest",
            coverage=cast(CoverageIndex, None),
        ),
        facets_pinned=False,
    )


@pytest.mark.parametrize(
    ("open_axes", "counted"),
    [
        pytest.param(frozenset({"origin"}), {"Loans": 1}, id="open-creditor"),
        pytest.param(frozenset(), {"Bonds": 1, "Loans": 1}, id="no-open-axis"),
    ],
)
def test_a_pick_leaving_an_open_axis_undeclared_counts_no_series(monkeypatch, open_axes, counted):
    """With the creditor open, the bonds pick's resubmit refuses `open_role_unavailable`, so it
    counts nothing.
    """
    [fact] = _instrument_facts(
        monkeypatch,
        open_axes=open_axes,
        answer_members=(),
        series=lambda sv: _served(**{sv: 1}),
    )

    assert {value: len(series) for value, series in fact.served.items() if series} == counted


@pytest.mark.parametrize(
    ("answer_member", "counted"),
    [("Debt_Total", True), ("Debt_Loans", False)],
    ids=["total-served", "part-served"],
)
def test_a_menu_without_data_has_a_zero_fact_unless_the_answer_serves_an_option(
    monkeypatch, answer_member, counted
):
    facts = _instrument_facts(
        monkeypatch, open_axes=frozenset(), answer_members=(answer_member,), series=lambda sv: {}
    )

    assert [fact.served for fact in facts] == ([{"Bonds": {}, "Loans": {}}] if counted else [])


def test_a_merged_answer_counts_its_alternatives_and_offers_conversions_over_its_members(
    monkeypatch,
):
    members = list(dict.fromkeys(row[0] for row in _ROWS))
    coverage = patch_coverage(monkeypatch, _ROWS, role_names=dict.fromkeys(members, _ROLE_NAMES))
    education = _crs_region(monkeypatch, bound={_PURPOSE: "CRSPurposeCode11110"}, coverage=coverage)
    health = _crs_region(monkeypatch, bound={_PURPOSE: "CRSPurposeCode12220"}, coverage=coverage)
    health = replace(health, earliest_index=1)
    offered: list[tuple[int, tuple]] = []

    def record_offer(spec, *, members, plans):
        offered.append((len(members), plans))
        return spec

    monkeypatch.setattr("search.engine.same_shape.with_unit_conversion", record_offer)

    [merged], residual = _collapse([education, health], coverage)

    assert residual == []
    assert _alternatives(merged.spec) == {"commitments": 1}
    assert len(education.served_plans) == len(health.served_plans) == 1
    assert offered == [
        (
            len(education.served_members) + len(health.served_members),
            education.served_plans + health.served_plans,
        )
    ]


def _option(spec: Spec, prop: str, value: str) -> SlotOption:
    return next(o for o in _slot_menu(spec, prop).options if o.value.ref.ref == value)


def _assert_option_bounds_its_pick(rows: int | None, exact: bool | None, pick: Spec) -> None:
    download = pick.resolved.download
    assert download is not None and download.rows is not None and rows is not None
    if exact:
        assert rows == download.rows
    else:
        assert rows >= download.rows


def _pick(monkeypatch, *, bound: dict[str, str], option: tuple[str, str], **read) -> tuple:
    base = _crs_region(monkeypatch, bound=bound, **read)
    assert base.status == "definite", base.no_data_reason
    prop, value = option
    picked = _crs_region(monkeypatch, bound={**bound, prop: value}, **read)
    assert picked.status == "definite", picked.no_data_reason
    found = _option(base.specs[0], prop, value)
    return found.served_rows, found.served_rows_exact, picked.specs[0]


_EUR_CURRENT = IdentityFacetValueRequest(
    request=IdentityUnitRequest(currency="EUR", prices="current")
)
_EUR_CONSTANT = IdentityFacetValueRequest(
    request=IdentityUnitRequest(currency="EUR", prices="constant", base_year=2021)
)

# Same provenance, another method, so a read elects one of the two.
_OTHER_METHOD = {
    "crs": FacetMetadata(provenance_id=_CRS_PROVENANCE),
    "crs_other": FacetMetadata(provenance_id=_CRS_PROVENANCE, measurement_method="Other"),
}
# Germany's deflator lacks 2019.
_DONORS_IN_2019 = [
    (_PROJECT_EDUCATION, "crs", _DEU, _GTM, [2019, 2020]),
    (_PROJECT_EDUCATION, "crs", _FRA, _GTM, [2019]),
    (_PROJECT_HEALTH, "crs", _DEU, _GTM, [2020]),
]
_TWO_DONORS_DIFFERENT_LAST_YEARS = [
    (_PROJECT_EDUCATION, "crs", _DEU, _GTM, [2019, 2020]),
    (_PROJECT_EDUCATION, "crs", _FRA, _GTM, [2021]),
    (_PROJECT_HEALTH, "crs", _DEU, _GTM, [2020]),
]


@pytest.mark.parametrize(
    ("bound", "option", "read", "exact"),
    [
        pytest.param({}, (_MODALITY, "CRSCooperationModalityC01"), {}, True, id="unbound-slot"),
        pytest.param({}, (_FLOW, _OOF), {}, True, id="bound-slot"),
        # `latest` serves 2021, which only technical assistance has of Germany's aid.
        pytest.param(
            {}, (_MODALITY, "CRSCooperationModalityD02"), {"window": "latest"}, True, id="latest"
        ),
        pytest.param(
            {},
            (_PURPOSE, "CRSPurposeCode110"),
            {"window": TimeWindow(start_year=2020, end_year=2021)},
            True,
            id="ranged-window",
        ),
        pytest.param(
            {},
            (_MODALITY, "CRSCooperationModalityC01"),
            {"facets": {"provenance": IdentityBindingValue(ref=_CRS_PROVENANCE)}},
            False,
            id="source-pinned",
        ),
        pytest.param(
            {},
            (_MODALITY, "CRSCooperationModalityC01"),
            {
                "facets": {"unit": _EUR_CURRENT},
                "facet_metadata": {
                    "crs": FacetMetadata(provenance_id=_CRS_PROVENANCE, unit="CurrencyUSD")
                },
            },
            True,
            id="converted",
        ),
        pytest.param(
            {},
            (_MODALITY, "CRSCooperationModalityC01"),
            {
                "facets": {"unit": _EUR_CONSTANT},
                "origins": (_DEU, _FRA),
                "rows": _DONORS_IN_2019,
                "facet_metadata": {
                    "crs": FacetMetadata(provenance_id=_CRS_PROVENANCE, unit="CurrencyUSD")
                },
            },
            True,
            id="constant-prices-with-a-donor-missing-a-deflator-year",
        ),
        pytest.param(
            {},
            (_PURPOSE, "CRSPurposeCode110"),
            {
                "origins": (_DEU, _FRA),
                "rows": [
                    (_PROJECT_EDUCATION, "crs", _DEU, _GTM, [2019, 2020]),
                    (_PROJECT_EDUCATION, "crs_other", _FRA, _GTM, [2021]),
                    (_PROJECT_HEALTH, "crs", _DEU, _GTM, [2020]),
                ],
                "facet_metadata": _OTHER_METHOD,
            },
            False,
            id="a-member-split-across-facets-by-donor",
        ),
        pytest.param(
            {},
            (_PURPOSE, "CRSPurposeCode110"),
            {
                "rows": [
                    (_PROJECT_EDUCATION, "crs", _DEU, _GTM, [2019]),
                    (_PROJECT_EDUCATION, "crs_more", _DEU, _GTM, [2020]),
                ],
                # An unstated coverage facet is a cadence of its own, so both state annual.
                "facet_metadata": {
                    "crs": FacetMetadata(provenance_id=_CRS_PROVENANCE, observation_period="P1Y"),
                    "crs_more": FacetMetadata(
                        provenance_id=_CRS_PROVENANCE, observation_period="P1Y"
                    ),
                },
            },
            True,
            id="two-facets-in-one-collapse-group",
        ),
        pytest.param(
            {},
            (_MODALITY, "CRSCooperationModalityC01"),
            {
                "origins": (_DEU, _FRA),
                "rows": _TWO_DONORS_DIFFERENT_LAST_YEARS,
                "window": "latest",
            },
            True,
            id="latest-with-donors-ending-in-different-years",
        ),
    ],
)
def test_an_options_rows_are_its_picks_download_rows(monkeypatch, bound, option, read, exact):
    """A count is exact unless the answer pins a facet value. At constant prices Germany's 2019 rows
    drop.
    """
    rows, rows_exact, pick = _pick(monkeypatch, bound=bound, option=option, **read)

    assert rows_exact is exact
    _assert_option_bounds_its_pick(rows, rows_exact, pick)
    if "unit" in read.get("facets", {}):
        assert pick.resolved.download.rows_exact is True


@pytest.mark.parametrize(
    ("option", "exact"),
    [
        pytest.param((_MODALITY, "CRSCooperationModalityC01"), False, id="members-in-two-facets"),
        pytest.param((_PURPOSE, "CRSPurposeCode110"), True, id="members-in-one-facet"),
    ],
)
def test_a_bulk_read_options_rows_are_exact_only_in_one_facet(
    monkeypatch, search_settings, option, exact
):
    """A bulk read takes one facet for all members, so a pick spanning two facets counts only an
    upper bound.
    """
    search_settings(obs_preview_max_pairs=1)
    rows = [
        (_PROJECT_EDUCATION, "crs", _DEU, _GTM, [2019, 2020]),
        (_PROJECT_EDUCATION, "crs", _FRA, _GTM, [2021]),
        (_PROJECT_HEALTH, "crs_health", _DEU, _GTM, [2020]),
    ]
    metadata = {
        "crs": FacetMetadata(provenance_id=_CRS_PROVENANCE),
        "crs_health": FacetMetadata(provenance_id=_CRS_PROVENANCE),
    }

    rows_counted, rows_exact, pick = _pick(
        monkeypatch, bound={}, option=option, origins=(), rows=rows, facet_metadata=metadata
    )

    assert rows_exact is exact
    _assert_option_bounds_its_pick(rows_counted, rows_exact, pick)


@pytest.mark.parametrize("health_year", [2020, 2021], ids=["years-differ", "years-agree"])
def test_a_merged_option_is_counted_where_its_parts_elect_one_year(monkeypatch, health_year):
    """A pick reads one year for both parts, so the count is stated only when both elect 2021."""
    rows = [
        (_PROJECT_EDUCATION, "crs", _DEU, _GTM, [2020]),
        (_PROJECT_EDUCATION, "crs", _FRA, _GTM, [2021]),
        (_PROJECT_HEALTH, "crs", _DEU, _GTM, [health_year]),
    ]
    members = list(dict.fromkeys(row[0] for row in rows))
    coverage = patch_coverage(monkeypatch, rows, role_names=dict.fromkeys(members, _ROLE_NAMES))
    read = {"origins": (_DEU, _FRA), "rows": rows, "coverage": coverage, "window": "latest"}
    education = _crs_region(monkeypatch, bound={_PURPOSE: "CRSPurposeCode11110"}, **read)
    health = _crs_region(monkeypatch, bound={_PURPOSE: "CRSPurposeCode12220"}, **read)

    [merged], _residual = _collapse([education, replace(health, earliest_index=1)], coverage)

    option = _option(merged.spec, _MODALITY, "CRSCooperationModalityC01")
    pick = _crs_region(monkeypatch, bound={}, definition=merged.spec.definition, **read).specs[0]
    assert pick.resolved.download is not None
    assert pick.resolved.download.rows == (2 if health_year == 2021 else 1)
    assert (option.served_rows, option.served_rows_exact) == (
        (2, True) if health_year == 2021 else (None, None)
    )


def test_a_measure_alternatives_rows_are_its_resubmits_download_rows(monkeypatch):
    spec = _resubmit(monkeypatch)
    [alternative] = spec.resolved.alternative_measures or []

    picked = _crs_region(monkeypatch, bound={}, definition=alternative.definition)

    assert picked.status == "definite", picked.no_data_reason
    assert alternative.served_rows_exact is True
    _assert_option_bounds_its_pick(alternative.served_rows, True, picked.specs[0])


_LIFE_EXPECTANCY_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": "Person",
    "measured_property": "lifeExpectancy",
    "stat_type": "measuredValue",
}
_KEN = "country/KEN"


def _life_expectancy_obs() -> dict[str, list]:
    """Men's series is trimmed to 40 points so the two options count differently."""
    recorded = _load_json("graph_obs.json")
    obs = {
        f"LifeExpectancy_Person_{g}|{_KEN}": recorded[f"LifeExpectancy_Person_{g}|{_KEN}"]
        for g in ("Female", "Male")
    }
    obs[f"LifeExpectancy_Person_Male|{_KEN}"] = [
        {**facet, "earliestDate": "1984", "obsCount": 40}
        if facet["provenanceId"] == "dc/base/WorldDevelopmentIndicators"
        else facet
        for facet in obs[f"LifeExpectancy_Person_Male|{_KEN}"]
    ]
    return obs


def test_a_probed_options_rows_are_its_picks_download_rows():
    obs = _life_expectancy_obs()
    materialise_graph, materialise_sdmx = materialise_double_from_obs(obs)
    shape = ShapeDraft(
        shape_id="life-expectancy",
        label="life expectancy",
        pop_type_dcid="Person",
        meas_prop_dcid="lifeExpectancy",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(SlotKeyDraft(axis="how", property_dcid="gender", label="gender"),),
        sv_arc_facts={
            f"LifeExpectancy_Person_{g}": {
                **_gender_arcs(g),
                "measuredProperty": {"nodes": [{"dcid": "lifeExpectancy"}]},
            }
            for g in ("Female", "Male")
        },
    )
    menus, _warning = _maybe_enrich_slot_options(
        shape,
        [
            SlotBindingDraft(
                axis="how", property_dcid="gender", kind="value", value_dcids=["Female"]
            )
        ],
        [_gender_options("Female", "Male")],
        identity_version="spec1",
        entities={"observationAbout": [_KEN]},
        date_request=None,
        graph=FakeGraph(obs=obs),
        materialise_graph=materialise_graph,
        include_option_coverage=True,
        facets_pinned=False,
        open_axes=frozenset(),
    )
    [male] = [o for menu in menus for o in menu.options if o.value.ref.ref == "Male"]

    identity = make_identity(
        _LIFE_EXPECTANCY_SHAPE,
        [_value_slot("how", "gender", "gender", "Male", "Male")],
        entities=[subject_entity(_KEN)],
    )
    region = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(
            identity=identity,
        ),
        graph=FakeGraph(obs=obs),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(
            FakeGraph(obs=obs),
            EngineOptions(
                materialise_graph=with_member_arcs(materialise_graph, FakeGraph(obs=obs)),
                materialise_sdmx=materialise_sdmx,
            ),
        ),
    )

    assert region.status == "definite", region.no_data_reason
    assert (male.served_rows, male.served_rows_exact) == (40, True)
    _assert_option_bounds_its_pick(male.served_rows, male.served_rows_exact, region.specs[0])


def test_a_series_two_facets_serve_in_different_years_counts_an_upper_bound(monkeypatch):
    """Each facet has its own method, so a pick downloads one year while the option counts two."""
    rows = [
        (_PROJECT_EDUCATION, "crs", _DEU, _GTM, [2019]),
        (_PROJECT_EDUCATION, "crs_other", _DEU, _GTM, [2021]),
        (_PROJECT_HEALTH, "crs", _DEU, _GTM, [2020]),
    ]
    metadata = {
        "crs": FacetMetadata(provenance_id=_CRS_PROVENANCE),
        "crs_other": FacetMetadata(provenance_id=_CRS_PROVENANCE, measurement_method="Other"),
    }

    served_rows, exact, pick = _pick(
        monkeypatch,
        bound={},
        option=(_PURPOSE, "CRSPurposeCode110"),
        rows=rows,
        facet_metadata=metadata,
    )

    assert pick.resolved.download is not None
    assert (served_rows, exact, pick.resolved.download.rows) == (2, False, 1)


@pytest.mark.parametrize(
    ("names", "named", "unnamed", "label"),
    [
        pytest.param(
            _CATALOGUE.entity_names,
            (("Germany", (2019,), (2020,)),),
            0,
            "Germany",
            id="named",
        ),
        pytest.param({}, (), 1, "", id="no-name-held-counts-it"),
    ],
)
def test_a_constant_price_answer_names_the_donor_years_its_deflators_leave_out(
    monkeypatch, names, named, unnamed, label
):
    region = _crs_region(
        monkeypatch,
        bound={},
        origins=(_DEU, _FRA),
        rows=_DONORS_IN_2019,
        facets={"unit": _EUR_CONSTANT},
        facet_metadata={"crs": FacetMetadata(provenance_id=_CRS_PROVENANCE, unit="CurrencyUSD")},
        catalogue=replace(_CATALOGUE, entity_names=names),
    )

    assert region.status == "definite", region.no_data_reason
    assert [(w.code, w.params) for w in region.warnings] == [
        (
            "deflator_missing_omitted",
            {
                "count": 1,
                "entities": [_DEU],
                "entity_labels": [label],
                "entity_years": ["2019"],
            },
        )
    ]
    assert [
        (fact.binding_ref, fact.omitted_years, fact.omitted_unnamed)
        for fact in region.departure_facts.values()
        if fact.code == "year_unavailable"
    ] == [("unit:", named, unnamed)]
    download = region.specs[0].resolved.download
    assert download is not None
    assert (download.rows, download.rows_exact) == (3, True)


def test_a_constant_price_answer_the_tables_cannot_count_warns_rows_may_be_left_out(
    monkeypatch,
):
    """With no recipe for the CRS provenance the catalogue cannot say whose rows are left out."""
    region = _crs_region(
        monkeypatch,
        bound={},
        origins=(_DEU, _FRA),
        rows=_DONORS_IN_2019,
        facets={"unit": _EUR_CONSTANT},
        facet_metadata={"crs": FacetMetadata(provenance_id=_CRS_PROVENANCE, unit="CurrencyUSD")},
        catalogue=replace(_CATALOGUE, recipes={}),
    )

    assert region.status == "definite", region.no_data_reason
    assert [(w.code, w.params) for w in region.warnings] == [("deflator_missing_omitted", None)]
    assert [
        (fact.binding_ref, fact.omitted_years, fact.omission_undecided)
        for fact in region.departure_facts.values()
        if fact.code == "year_unavailable"
    ] == [("unit:", (), True)]
    download = region.specs[0].resolved.download
    assert download is not None
    assert download.rows_exact is False


_DAC2A_MEMBER = "Amount_FinancialFlow_Disbursement_DAC2aAidType210_Nominal"


def test_a_dac2a_donor_menu_gives_the_trust_funds_dac2a_kind():
    """The IMF trust funds are a total in DAC2A and a party in the CRS."""
    shape = ShapeDraft(
        shape_id="s",
        label="s",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(),
    )
    facts = [
        RoleAxisFactInput(
            role="origin",
            member_dcids=frozenset({"IMFConcessionalTrustFunds", "InternationalMonetaryFund"}),
        )
    ]
    menus, _warn = _build_and_enrich_entity_options(
        shape,
        {},
        [],
        [_DAC2A_MEMBER],
        date_request=None,
        graph=FakeGraph(),
        sdmx=FakeSdmxClient(),
        include_option_coverage=True,
        role_axis_facts=facts,
    )
    kinds = {o.value.ref.ref: o.party_kind for menu in menus for o in menu.options}
    assert kinds == {"IMFConcessionalTrustFunds": "total", "InternationalMonetaryFund": "party"}
