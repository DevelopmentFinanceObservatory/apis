"""The sources an answer offers, minted from its origin (`engine.sources.mint.mint_sources`).

The contract: every offered row's entry, posted unchanged through the dataset_resubmit
door, answers the Spec the row names, on the measure it names, and the way back through
the origin row answers the first answer's Spec. The index and release are
`test_iati_dataset`'s. The coverage snapshot holds DAC2a's net and gross ODA, humanitarian
aid (216) and ODA grants (201) from the UK to Kenya, DAC2a's net ODA from France to Kenya,
the CRS's gross basic nutrition disbursements from the UK to Kenya and its humanitarian
other official flows (purposes 720 and 730), and the FCDO's IATI disbursements to Kenya and
Uganda, each in 2022 to 2025.
"""

from __future__ import annotations

import dataclasses
import weakref
from collections.abc import Iterable, Mapping, Sequence

import pytest

from code_index.declarations import DAC2A_INCLUSIVE
from code_index.role_classes import class_members
from code_index.shared import get_index, per_index
from dfo_platform.lru_memo import LruMemo
from search.engine import core as search_core
from search.engine.extract import ExtractedDate, ExtractedEntity
from search.engine.retrieval import bound_values
from search.engine.retrieval.official_donors import (
    class_within,
    lists_beside_official,
    official_parties,
)
from search.engine.sources import mint as mint_module
from search.engine.sources.mint import GreyedSource, MintedSource, SourceOffer, mint_sources
from search.engine.spec_id import identity_spec_id
from search.models import (
    AskedMeasure,
    Assumption,
    BaseIdentity,
    DatasetResubmitInput,
    DefinitePart,
    IdentityBindingValue,
    PartAsked,
    PartOrigin,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityEntry,
)
from series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.engine._fake_coverage import CoverageRow, patch_coverage
from tests.engine._fake_sdmx import FakeSdmxClient
from tests.engine._harness import offline_resolve
from tests.engine.test_aid_dataset_bind_e2e import _arcs
from tests.engine.test_composite_resubmit_mint import _dac2a as _dac2a_resubmits
from tests.engine.test_dac2a_destination_populations import _IMPUTED_ONLY
from tests.engine.test_dac2a_destination_populations import _identity as _dac2a_france
from tests.engine.test_iati_dataset import (
    _CRS,
    _CRS_DISBURSEMENTS,
    _DAC2A,
    _DAC2A_NET_ODA,
    _FCDO,
    _FCDO_PARTY,
    _GBR,
    _IATI,
    _IATI_DISBURSEMENTS,
    _KEN,
    _UGA,
    _DefaultSeatLLM,
    _extender_release,  # noqa: F401  # autouse fixture
    _resolve,
    _role_names,
    listing,  # noqa: F401  # fixture
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures("listing")

_DAC1 = "provenance/OECDDAC1"
_DAC2B = "provenance/OECDDAC2B"
_FRA = "country/FRA"
_DAC2A_GROSS_ODA = "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal"
_DAC2A_HUMANITARIAN = "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType216_Nominal"
_DAC2A_GRANTS = (
    "Amount_FinancialFlow_Gross_Disbursement_DACTypeOfFinanceGrants_DAC2aAidType201_Nominal"
)
_CRS_EMERGENCY = "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow21_CRSTypeOfFinance110_CRSPurposeCode720_Nominal"
_CRS_RECONSTRUCTION = "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow21_CRSTypeOfFinance421_CRSPurposeCode730_Nominal"
_HUMANITARIAN_PURPOSES = ["CRSPurposeCode720", "CRSPurposeCode730", "CRSPurposeCode740"]
_YEARS = [2022, 2023, 2024, 2025]
_TO_KENYA = ExtractedEntity(text="Kenya", span="Kenya", role="recipient", cue="to")
_FROM_THE_UK = ExtractedEntity(text="the UK", span="the UK", role="source", cue="from")
_IN_2024 = ExtractedDate(kind="point", start="2024")
_LATEST = ExtractedDate(kind="latest")
_MEMBERS = (
    _DAC2A_NET_ODA,
    _DAC2A_GROSS_ODA,
    _DAC2A_HUMANITARIAN,
    _DAC2A_GRANTS,
    _CRS_DISBURSEMENTS,
    _CRS_EMERGENCY,
    _CRS_RECONSTRUCTION,
    _IATI_DISBURSEMENTS,
)


_FACETS = {
    "dac2a": FacetMetadata(provenance_id=_DAC2A, unit="USD"),
    "crs": FacetMetadata(provenance_id=_CRS, unit="USD"),
    "fcdo": FacetMetadata(provenance_id=_FCDO, unit="USD"),
}


@pytest.fixture(autouse=True)
def _coverage(_extender_release: None, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    rows: list[CoverageRow] = [
        (_DAC2A_NET_ODA, "dac2a", _GBR, _KEN, _YEARS),
        (_DAC2A_NET_ODA, "dac2a", _FRA, _KEN, _YEARS),
        (_DAC2A_GROSS_ODA, "dac2a", _GBR, _KEN, _YEARS),
        (_DAC2A_HUMANITARIAN, "dac2a", _GBR, _KEN, _YEARS),
        (_DAC2A_GRANTS, "dac2a", _GBR, _KEN, _YEARS),
        (_CRS_DISBURSEMENTS, "crs", _GBR, _KEN, _YEARS),
        (_CRS_EMERGENCY, "crs", _GBR, _KEN, _YEARS),
        (_CRS_RECONSTRUCTION, "crs", _GBR, _KEN, _YEARS),
        (_IATI_DISBURSEMENTS, "fcdo", _FCDO_PARTY, _KEN, _YEARS),
        (_IATI_DISBURSEMENTS, "fcdo", _FCDO_PARTY, _UGA, _YEARS),
    ]
    patch_coverage(monkeypatch, rows, role_names=_role_names(_MEMBERS), facet_metadata=_FACETS)


def _graph(
    variable: str, *recalled: str, also: Mapping[str, Sequence[str]] | None = None
) -> FakeGraph:
    """A graph holding every StatVar of DAC2a and DAC2b and each of `_MEMBERS`, whose
    recall returns `recalled` for `variable`, and the StatVars `also` maps each other
    variable to for it, with Kenya, Uganda, the UK and France resolving."""
    index = get_index()
    held = {
        row.dcid for row in index.statvars if _DAC2A in row.datasets or _DAC2B in row.datasets
    } | set(_MEMBERS)
    return FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            _UGA: {"label": "Uganda", "type": "Country"},
            _GBR: {"label": "United Kingdom", "type": "Country"},
            _FRA: {"label": "France", "type": "Country"},
            _FCDO_PARTY: {"label": "FCDO", "type": "GovernmentOrganization"},
            **{
                dcid: {"label": dcid, "type": "StatisticalVariable", "arcs": _arcs(dcid)}
                for dcid in sorted(held)
            },
        },
        detect={
            text: {
                "svs": list(svs),
                "cosine_scores": [0.9 - 0.05 * rank for rank in range(len(svs))],
            }
            for text, svs in {variable: recalled, **(also or {})}.items()
        },
        resolve={"Kenya": _KEN, "Uganda": _UGA, "the UK": _GBR, "France": _FRA},
    )


def _snapshot():
    return search_core.get_coverage_service().snapshot()


def _asked_part(
    variable: str, date: ExtractedDate, entities: Sequence[ExtractedEntity], *recalled: str
) -> DefinitePart:
    """The one part answering "`variable` `entities`" over `date`."""
    llm = _DefaultSeatLLM(variable, date=date, entities=tuple(entities))
    places = " ".join(f"{entity.cue} {entity.text}" for entity in entities)
    response = _resolve(f"{variable} {places}", llm, _graph(variable, *recalled))
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


def _origin(part: DefinitePart) -> PartOrigin:
    """The origin of `part`: its own, or the one it carries."""
    if part.origin is not None:
        return part.origin
    assert part.asked is not None
    return PartOrigin(
        identity=part.spec.definition.identity,
        entity_groups=part.spec.resolved.entity_groups,
        assumptions=part.assumptions,
        asked=part.asked,
    )


def _post(*entries: ResubmitIdentityEntry) -> list[DefinitePart]:
    """The parts the dataset_resubmit door answers for `entries`, each definite."""
    response = offline_resolve(
        ResolveRequest(
            input=DatasetResubmitInput(entries=list(entries)), response_options=ResolveOptions()
        ),
        graph=_graph("ODA"),
        llm=_DefaultSeatLLM("ODA", date=_IN_2024, entities=(_TO_KENYA,)),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    parts = list(response.parts)
    for part in parts:
        assert isinstance(part, DefinitePart), part
    return parts  # type: ignore[return-value]  # each asserted definite above


def _posted_origin(document: dict, *, elected: Iterable[str] = ()) -> PartOrigin:
    """The origin of the part the door answers for identity `document`, with the measure
    axes in `elected` read as the election's and the others as named."""
    (part,) = _post(
        ResubmitIdentityEntry(variable_text="aid", identity=BaseIdentity.model_validate(document))
    )
    assert part.asked is not None
    measure = [
        AskedMeasure(
            axis=item.axis, value=item.value, kind="elected" if item.axis in elected else "named"
        )
        for item in part.asked.measure
    ]
    return PartOrigin(
        identity=part.spec.definition.identity,
        entity_groups=part.spec.resolved.entity_groups,
        assumptions=part.assumptions,
        asked=PartAsked(measure=measure, window=part.asked.window),
    )


def _dac2a(code: str, *, finance: bool = False) -> dict:
    """DAC2a's gross disbursements of aid type `code` from the UK to Kenya in 2024, with
    the type of finance open where `finance`, for an aid type whose rows state one."""
    document = {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "FinancialFlow",
            "measured_property": "amount",
            "stat_type": "measuredValue",
            "measurement_qualifier": "Nominal",
        },
        "slots": [
            {"property": "dac2aAidType", "binding": {"state": "value", "ref": code}},
            {"property": "financialFlowType", "binding": {"state": "value", "ref": "Disbursement"}},
            {"property": "nettingBasis", "binding": {"state": "value", "ref": "Gross"}},
        ],
        "entities": {"origin": [_GBR], "destination": [_KEN]},
        "requested_window": {"kind": "range", "start_year": 2024, "end_year": 2024},
        "facets": {"provenance": {"state": "value", "ref": _DAC2A}},
    }
    if finance:
        document["slots"].append({"property": "dacTypeOfFinance", "binding": {"state": "unbound"}})
    return document


def _menu(origin: PartOrigin) -> tuple[MintedSource, ...]:
    return mint_sources(origin, variable_text="aid", coverage=_snapshot())


def _offers(menu: Sequence[MintedSource]) -> dict[str, SourceOffer]:
    return {row.dataset: row for row in menu if isinstance(row, SourceOffer)}


def _greyed(menu: Sequence[MintedSource]) -> dict[str, str]:
    return {row.dataset: row.reason for row in menu if isinstance(row, GreyedSource)}


def _slots(offer: SourceOffer) -> dict[str, object]:
    """The binding of each bound slot of `offer`'s identity: a code, or a sorted list."""
    out: dict[str, object] = {}
    for slot in offer.entry.identity.model_dump(mode="json")["slots"]:
        binding = slot["binding"]
        if binding["state"] == "value":
            out[slot["property"]] = binding["ref"]
        elif binding["state"] == "set":
            out[slot["property"]] = sorted(binding["refs"])
    return out


def _asked_oda(date: ExtractedDate = _IN_2024, *entities: ExtractedEntity) -> PartOrigin:
    return _origin(
        _asked_part("ODA", date, entities or (_TO_KENYA,), _DAC2A_NET_ODA, _IATI_DISBURSEMENTS)
    )


def _crs_humanitarian() -> dict:
    """The CRS's gross humanitarian disbursements (purposes 720, 730 and 740) from the UK
    to Kenya in 2024, every other code open."""
    document = _dac2a("DAC2aAidType216")
    document["slots"] = [
        {"property": "crsCooperationModality", "binding": {"state": "unbound"}},
        {"property": "crsPurpose", "binding": {"state": "set", "refs": _HUMANITARIAN_PURPOSES}},
        {"property": "crsTypeOfFinance", "binding": {"state": "unbound"}},
        {"property": "crsTypeOfFlow", "binding": {"state": "unbound"}},
        *document["slots"][1:],
    ]
    document["facets"] = {"provenance": {"state": "value", "ref": _CRS}}
    return document


def _iati_disbursements() -> dict:
    """IATI's disbursements to Kenya in 2024 over every flow, purpose and finance type."""
    document = _crs_humanitarian()
    document["slots"] = [
        *(
            {"property": system, "binding": {"state": "unbound"}}
            for system in (
                "crsCooperationModality",
                "crsPurpose",
                "crsTypeOfFinance",
                "crsTypeOfFlow",
                "financingResource",
            )
        ),
        {
            "property": "iatiTransactionType",
            "binding": {"state": "value", "ref": "IATITransactionTypeDisbursements"},
        },
        *document["slots"][4:],
    ]
    document["entities"] = {"destination": [_KEN]}
    del document["facets"]
    return document


_MEASURE = ("financialFlowType", "nettingBasis")

# Each origin the contract reads: the answers of fixture questions, and identities posted
# through the door.
_ORIGINS = {
    "oda-to-kenya": lambda: _asked_oda(),
    "oda-to-kenya-latest": lambda: _asked_oda(_LATEST),
    "oda-from-the-uk-to-kenya": lambda: _asked_oda(_IN_2024, _FROM_THE_UK, _TO_KENYA),
    "net-oda-to-kenya": lambda: _origin(
        _asked_part("net ODA", _IN_2024, (_TO_KENYA,), _DAC2A_NET_ODA, _IATI_DISBURSEMENTS)
    ),
    "basic-nutrition-aid-to-kenya": lambda: _origin(
        _asked_part(
            "basic nutrition aid", _IN_2024, (_TO_KENYA,), _CRS_DISBURSEMENTS, _IATI_DISBURSEMENTS
        )
    ),
    "dac2a-humanitarian": lambda: _posted_origin(_dac2a("DAC2aAidType216"), elected=_MEASURE),
    "crs-humanitarian": lambda: _posted_origin(_crs_humanitarian(), elected=_MEASURE),
    "iati-disbursements-to-kenya": lambda: _posted_origin(_iati_disbursements(), elected=_MEASURE),
    "dac2a-oda-grants": lambda: _posted_origin(
        _dac2a("DAC2aAidType201", finance=True), elected=_MEASURE
    ),
}


_OFFERED = {
    "oda-to-kenya": [_DAC2A, _IATI],
    "oda-to-kenya-latest": [_DAC2A, _IATI],
    "oda-from-the-uk-to-kenya": [_DAC2A, _IATI],
    "net-oda-to-kenya": [_DAC2A],
    "basic-nutrition-aid-to-kenya": [_CRS, _IATI],
    "dac2a-humanitarian": [_CRS, _DAC2A],
    "crs-humanitarian": [_CRS, _DAC2A],
    "iati-disbursements-to-kenya": [_CRS, _DAC2A, _IATI],
    "dac2a-oda-grants": [_CRS, _DAC2A, _IATI],
}


@pytest.mark.parametrize("name", list(_ORIGINS))
def test_every_offer_answers_the_spec_and_measure_it_names(name: str):
    """Each row offered for each origin, its entry posted unchanged through the
    dataset_resubmit door, answers the row's spec_id on the row's measure label, over the
    row's years and with its series in the last of them, and carries the origin back. The
    origin's own row answers the origin's Spec. Every dataset of the quantity has a row, in
    serving order."""
    origin = _ORIGINS[name]()
    menu = _menu(origin)
    offers = _offers(menu)
    assert sorted(offers) == sorted(_OFFERED[name])
    assert [row.dataset for row in menu] == [_CRS, _DAC1, _DAC2A, _DAC2B, _IATI]

    _assert_offers_answer(origin, offers)
    (home,) = (offer for offer in offers.values() if offer.origin)
    assert home.spec_id == _post(home.entry)[0].spec.spec_id
    assert home.entry.identity == origin.identity


def _assert_offers_answer(origin: PartOrigin, offers: Mapping[str, SourceOffer]) -> None:
    """Each of `offers`, its entry posted unchanged through the dataset_resubmit door,
    answers the row's spec_id on the row's measure label, over the row's years and with its
    series in the last of them, and carries `origin` back with the spec_ids of the menu's
    rows among its offers, so the click keeps it."""
    for dataset, offer in offers.items():
        (clicked,) = _post(offer.entry)
        assert clicked.spec.spec_id == offer.spec_id, dataset
        assert clicked.spec.resolved.measure_label == offer.measure_label, dataset
        download, headline = clicked.spec.resolved.download, clicked.spec.resolved.headline
        assert download is not None and download.window is not None, dataset
        assert (download.window.start_year, download.window.end_year) == offer.years, dataset
        assert (None if headline is None else headline.series) == offer.series, dataset
        assert clicked.origin == offer.entry.origin, dataset
        assert clicked.origin is not None and clicked.origin.identity == origin.identity, dataset
        assert {row.spec_id for row in offers.values() if not row.origin} <= set(
            clicked.origin.offers
        ), dataset


def test_a_latest_row_states_the_one_year_its_request_answers(monkeypatch: pytest.MonkeyPatch):
    """The CRS's humanitarian aid to Kenya asked for the latest year reads four series: the
    UK's emergency response holds 2025, and the other three end in 2024. Each purpose
    elected alone would read 2025 for one series and 2024 for two, but the answer elects
    one year over the four (`CoverageIndex.elected_family_year`): 2025, held by one, is
    under half as full as 2024, held by all four. So the row states 2024 and four series,
    as its posted request answers."""
    patch_coverage(
        monkeypatch,
        [
            (_CRS_EMERGENCY, "crs", _GBR, _KEN, [2023, 2024, 2025]),
            (_CRS_EMERGENCY, "crs", _FRA, _KEN, [2023, 2024]),
            (_CRS_RECONSTRUCTION, "crs", _GBR, _KEN, [2023, 2024]),
            (_CRS_RECONSTRUCTION, "crs", _FRA, _KEN, [2023, 2024]),
        ],
        role_names=_role_names(_MEMBERS),
        facet_metadata=_FACETS,
    )
    document = _crs_humanitarian()
    document["entities"] = {"destination": [_KEN]}
    document["requested_window"] = {"kind": "latest"}
    origin = _posted_origin(document, elected=_MEASURE)

    offers = _offers(_menu(origin))

    home = offers[_CRS]
    assert (home.years, home.series) == ((2024, 2024), 4)
    _assert_offers_answer(origin, {_CRS: home})


def test_humanitarian_aid_translates_between_the_crs_purposes_and_dac2a_216():
    """DAC2a states humanitarian aid as aid type 216 and the CRS as purposes 720, 730 and
    740, in both directions; the CRS's row for DAC2a's answer counts more than ODA. DAC1 publishes no recipient, so it greys on that role before
    its codes are read, and DAC2b declares no humanitarian aid."""
    from_dac2a = _menu(_posted_origin(_dac2a("DAC2aAidType216"), elected=_MEASURE))
    from_crs = _menu(_posted_origin(_crs_humanitarian(), elected=_MEASURE))

    assert _slots(_offers(from_dac2a)[_CRS])["crsPurpose"] == _HUMANITARIAN_PURPOSES
    assert _slots(_offers(from_crs)[_DAC2A])["dac2aAidType"] == "DAC2aAidType216"
    # DAC2a holds ODA alone, and the CRS's humanitarian purposes count every flow.
    assert _offers(from_dac2a)[_CRS].caveats == ("concept_broader",)
    for menu in (from_dac2a, from_crs):
        assert _greyed(menu)[_DAC1] == "role_not_published"
        assert _greyed(menu)[_DAC2B] == "no_counterpart"


def test_an_elected_measure_falls_to_the_targets_default_and_a_named_one_greys():
    """ "ODA to Kenya" answers DAC2a's net ODA by election, so IATI offers its gross
    disbursements, marked as another measure. "Net ODA" names the netting basis IATI does
    not publish, so IATI greys. DAC2b states no ODA in either."""
    elected = _menu(_asked_oda())
    named = _menu(
        _origin(_asked_part("net ODA", _IN_2024, (_TO_KENYA,), _DAC2A_NET_ODA, _IATI_DISBURSEMENTS))
    )

    offer = _offers(elected)[_IATI]
    assert (offer.measure_differs, offer.caveats) == (True, ("overlapping_reporters",))
    assert _greyed(named)[_IATI] == "measure_not_published"
    assert _greyed(elected)[_DAC2B] == _greyed(named)[_DAC2B] == "no_counterpart"


def test_oda_grants_read_in_the_crs_as_two_code_systems():
    """DAC2a's ODA grants (201) read in the CRS as type of flow 10 with type of finance 100,
    a narrower scope than DAC2a's, which the row says."""
    offer = _offers(
        _menu(_posted_origin(_dac2a("DAC2aAidType201", finance=True), elected=_MEASURE))
    )[_CRS]

    slots = _slots(offer)
    assert (slots["crsTypeOfFlow"], slots["crsTypeOfFinance"]) == (
        "CRSTypeOfFlow10",
        "CRSTypeOfFinance100",
    )
    assert offer.caveats == ("concept_narrower",)


def test_a_switch_and_the_way_back_keep_one_menu_across_two_parts():
    """Two parts, DAC2a's ODA to Kenya and the CRS's basic nutrition aid. Switching the first
    to IATI rebuilds it as the offer and keeps the second; the switched part carries its
    origin, which mints the same menu, and the origin's row leads back to the first
    answer."""
    oda, nutrition = _ORIGINS["oda-to-kenya"](), _ORIGINS["basic-nutrition-aid-to-kenya"]()
    menu = _menu(oda)
    (stay,) = (row for row in _offers(_menu(nutrition)).values() if row.origin)
    first = _post(_offers(menu)[_DAC2A].entry, stay.entry)

    switched = _post(_offers(menu)[_IATI].entry, stay.entry)

    assert [part.spec.spec_id for part in switched] == [
        _offers(menu)[_IATI].spec_id,
        first[1].spec.spec_id,
    ]
    assert switched[0].origin == _offers(menu)[_IATI].entry.origin
    assert switched[0].origin is not None and switched[0].origin.identity == oda.identity
    assert _menu(_origin(switched[0])) == menu
    (back, kept) = _post(_offers(_menu(_origin(switched[0])))[_DAC2A].entry, stay.entry)
    assert [back.spec.spec_id, kept.spec.spec_id] == [part.spec.spec_id for part in first]


def test_a_table_holding_one_flow_scope_is_narrower_than_an_open_answer():
    """IATI's disbursements over every flow read in DAC2a as its own ODA, the one flow the
    table publishes, which the row says, and as its bilateral flows, as a fresh answer reads
    DAC2a's ODA to a recipient (`provider.with_bilateral_default`). The CRS declares IATI's
    open codes and reads them open."""
    offers = _offers(_menu(_ORIGINS["iati-disbursements-to-kenya"]()))

    assert offers[_DAC2A].caveats == ("concept_narrower",)
    assert _slots(offers[_DAC2A])["dac2aAidType"] == "DAC2aAidType206"
    assert offers[_DAC2A].entry.identity.facets == {
        "provenance": IdentityBindingValue(ref="provenance/ONEDAC2aBilateral")
    }
    assert offers[_CRS].caveats == ()
    assert "crsTypeOfFlow" not in _slots(offers[_CRS])


def test_a_target_whose_rows_hold_no_code_on_a_bound_system_greys(
    monkeypatch: pytest.MonkeyPatch,
):
    """ "Basic nutrition aid to Kenya" binds a CRS purpose. Where IATI's rows held no
    purpose at all, a row on them would read IATI's every purpose and answer its total,
    so IATI greys `not_declared` and the CRS still offers its row."""
    built = mint_module.target_rows

    def without_purposes(index, quantity, dataset):
        held = built(index, quantity, dataset)
        if dataset != _IATI:
            return held
        return dataclasses.replace(
            held,
            by_code={k: v for k, v in held.by_code.items() if k != "crsPurpose"},
            holding={k: v for k, v in held.holding.items() if k != "crsPurpose"},
            families=tuple((props - {"crsPurpose"}, rows) for props, rows in held.families),
        )

    origin = _ORIGINS["basic-nutrition-aid-to-kenya"]()
    assert _IATI in _offers(_menu(origin))
    monkeypatch.setattr(mint_module, "target_rows", without_purposes)

    menu = _menu(origin)

    assert _greyed(menu)[_IATI] == "not_declared"
    assert _CRS in _offers(menu)


@pytest.mark.parametrize("include", [None, ["partial"]], ids=["none", "partial"])
def test_a_latest_answer_mints_the_latest_year_with_its_held_back_years(
    include: list[str] | None,
):
    """ "ODA to Kenya" asked for the latest year mints each other dataset's row on the
    latest year, keeping the held-back years the origin's window includes."""
    origin = _ORIGINS["oda-to-kenya-latest"]()
    window = origin.identity.requested_window.model_copy(update={"include": include})
    origin = origin.model_copy(
        update={"identity": origin.identity.model_copy(update={"requested_window": window})}
    )

    offers = _offers(_menu(origin))

    for dataset, offer in offers.items():
        if offer.origin:
            continue
        posted = offer.entry.identity.requested_window
        assert (posted.kind, posted.include) == ("latest", include), dataset


def _usd_pinned(start: int) -> dict:
    """DAC2a's gross ODA from the UK to Kenya from `start` to 2024, in US dollars."""
    document = _dac2a("DAC2aAidType206")
    document["facets"]["unit"] = {"state": "value", "ref": "USD"}
    document["requested_window"] = {"kind": "range", "start_year": start, "end_year": 2024}
    return document


@pytest.mark.parametrize(
    ("start", "held", "row"),
    [
        pytest.param(2024, {"fcdo-eur": _YEARS}, "facet_not_available", id="euros-alone"),
        pytest.param(
            2022, {"fcdo": [2022, 2023], "fcdo-eur": _YEARS}, (2022, 2023), id="dollars-to-2023"
        ),
    ],
)
def test_a_row_counts_the_series_its_facet_pins_admit(
    start: int,
    held: Mapping[str, Sequence[int]],
    row: str | tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
):
    """An answer pinned to US dollars carries the pin to IATI's row, which counts IATI's
    dollar series alone, as its click reads them. With Kenya's disbursements in euros alone
    the row greys `facet_not_available`; with dollars to 2023 and euros to 2024 it offers
    2022 to 2023, the years its click serves."""
    patch_coverage(
        monkeypatch,
        [
            (_DAC2A_GROSS_ODA, "dac2a", _GBR, _KEN, _YEARS),
            *(
                (_IATI_DISBURSEMENTS, facet, _FCDO_PARTY, _KEN, years)
                for facet, years in held.items()
            ),
        ],
        role_names=_role_names(_MEMBERS),
        facet_metadata={**_FACETS, "fcdo-eur": FacetMetadata(provenance_id=_FCDO, unit="EUR")},
    )

    menu = _menu(_posted_origin(_usd_pinned(start), elected=_MEASURE))

    if isinstance(row, str):
        assert _greyed(menu)[_IATI] == row
        return
    offer = _offers(menu)[_IATI]
    assert offer.years == row
    (clicked,) = _post(offer.entry)
    window = clicked.spec.resolved.download.window  # type: ignore[union-attr]
    assert window is not None and (window.start_year, window.end_year) == row


_DAC1_ODA = "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType1010_Nominal"


def test_a_breakdown_the_question_asks_for_greys_a_dataset_without_it(
    monkeypatch: pytest.MonkeyPatch,
):
    """ "UK aid by recipient" asks for each recipient of the UK's ODA. DAC1 publishes the
    UK's ODA with no recipient, so its row greys `role_not_published` and offers no UK total
    in its place. A recipient side the answer opened by default, stated as an `open_role`
    assumption, asked for no breakdown, and DAC1 offers its total."""
    patch_coverage(
        monkeypatch,
        [
            (_DAC2A_GROSS_ODA, "dac2a", _GBR, _KEN, _YEARS),
            (_DAC1_ODA, "dac1", _GBR, ABSENT_ENTITY, _YEARS),
        ],
        role_names={
            **_role_names(_MEMBERS),
            _DAC1_ODA: RoleNames(donor="financingProvider", recipient=None),
        },
        facet_metadata={**_FACETS, "dac1": FacetMetadata(provenance_id=_DAC1, unit="USD")},
    )
    document = {**_dac2a("DAC2aAidType206"), "entities": {"origin": [_GBR]}}
    document["open_roles"] = ["destination"]
    asked = _posted_origin(document, elected=_MEASURE)
    filled = asked.model_copy(
        update={
            "assumptions": [
                Assumption(kind="open_role", binding_ref="where:", text="every recipient")
            ]
        }
    )

    assert asked.assumptions == []
    assert _greyed(_menu(asked))[_DAC1] == "role_not_published"
    offer = _offers(_menu(filled))[_DAC1]
    assert offer.entry.identity.open_roles is None
    assert offer.entry.identity.entities == {"origin": [_GBR]}


def test_a_composite_row_counts_the_series_its_components_serve(monkeypatch: pytest.MonkeyPatch):
    """France's ODA by recipient, inclusive of imputed multilateral flows, reads DAC2a's
    bilateral table and its imputed line. The origin's own row states the series the
    answer's headline counts over both lines, three, where the bilateral table alone holds
    one in the latest year."""
    (part,) = [_dac2a_resubmits(monkeypatch, _dac2a_france(DAC2A_INCLUSIVE), held=_IMPUTED_ONLY)()]
    assert part.asked is not None and part.spec.resolved.headline is not None

    (home,) = (row for row in _menu(_origin(part)) if isinstance(row, SourceOffer) and row.origin)

    assert home.series == part.spec.resolved.headline.series == 3
    download = part.spec.resolved.download
    assert download is not None and download.window is not None
    assert home.years == (download.window.start_year, download.window.end_year)


def test_a_second_mint_reads_what_the_release_holds_from_its_memos(
    monkeypatch: pytest.MonkeyPatch,
):
    """The first menu builds each other dataset's rows once (`build_target_rows`), each
    served family's antichain (`bound_values._family_served`) and each member set's held
    codes (`bound_values._members_held_codes`); a second menu of the same release builds
    none of them and mints the same rows."""
    origin = _ORIGINS["oda-to-kenya"]()
    monkeypatch.setattr(mint_module, "_TARGET_ROWS", weakref.WeakKeyDictionary())
    monkeypatch.setattr(bound_values, "_served_cache", {})
    monkeypatch.setattr(
        bound_values,
        "_held_codes_memo",
        per_index(lambda _index: LruMemo(bound_values._HELD_CODES_SIZE)),
    )
    built: list[str] = []

    def counting(module: object, name: str) -> None:
        build = getattr(module, name)

        def counted(*args: object, **kwargs: object) -> object:
            built.append(name)
            return build(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    counting(mint_module, "build_target_rows")
    counting(bound_values, "antichain_minimal_rows")
    counting(bound_values, "rows_held_codes")

    first = _menu(origin)
    assert sorted(set(built)) == ["antichain_minimal_rows", "build_target_rows", "rows_held_codes"]
    assert built.count("build_target_rows") == 4  # CRS, DAC1, DAC2b and IATI
    built.clear()
    assert _menu(origin) == first
    assert built == []
    bound_values.clear_family_memo()
    assert _menu(origin) == first
    assert "rows_held_codes" in built


def test_a_row_that_fails_to_mint_leaves_the_others(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """IATI's row raising greys it `mint_failed` and logs its dataset and the origin's
    spec_id; the origin's own row and every other row stand."""
    origin = _ORIGINS["oda-to-kenya"]()
    mint = mint_module._mint

    def failing(context, target):
        if target == _IATI:
            raise ValueError("a defect minting IATI")
        return mint(context, target)

    monkeypatch.setattr(mint_module, "_mint", failing)

    menu = _menu(origin)

    assert [row.dataset for row in menu] == [_CRS, _DAC1, _DAC2A, _DAC2B, _IATI]
    assert _greyed(menu)[_IATI] == "mint_failed"
    assert sorted(_offers(menu)) == [_DAC2A]
    (record,) = [r for r in caplog.records if r.name == mint_module.__name__]
    assert record.args == (_IATI, identity_spec_id(origin.identity))


def test_a_switch_keeping_an_official_donor_side_open_reads_the_official_donors():
    """An ODA answer whose donor side is open and restricted to official donors
    (`role_classes`) offers rows that keep the side open, and each keeps the restriction:
    the row's identity reads the official donors its own dataset lists there and no private
    one, and its posted answer says so (`official_donors_read`) where the dataset lists
    another class of donor beside the official ones."""
    document = {**_dac2a("DAC2aAidType206"), "entities": {"destination": [_KEN]}}
    document["open_roles"] = ["origin"]
    document["role_classes"] = {"origin": ["official"]}
    origin = _posted_origin(document, elected=_MEASURE)
    assert origin.identity.role_classes == {"origin": ["official"]}

    switched = {
        dataset: offer
        for dataset, offer in _offers(_menu(origin)).items()
        if not offer.origin and "origin" in (offer.entry.identity.open_roles or ())
    }

    assert _CRS in switched, "the CRS row leaves the donor side open"
    for dataset, offer in switched.items():
        identity = offer.entry.identity
        assert identity.role_classes == {"origin": ["official"]}, dataset
        read = class_within(identity)["origin"]
        assert read == frozenset(official_parties((dataset,))), dataset
        assert not read & frozenset(
            class_members(get_index(), axis="origin", datasets=(dataset,), classes=("private",))
        ), dataset
        (clicked,) = _post(offer.entry)
        stated = "official_donors_read" in [d.code for d in clicked.departures]
        assert stated is lists_beside_official((dataset,)), dataset
