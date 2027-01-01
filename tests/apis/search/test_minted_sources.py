"""The sources an answer offers, minted from its origin (`mint_sources`). The contract: every
offered row's dataset, described, answers the Spec and measure the row names, and the origin
row's dataset is the first answer's.
"""

from __future__ import annotations

import dataclasses
import weakref
from collections.abc import Iterable, Mapping, Sequence
from types import SimpleNamespace

import pytest

from dfo_apis.search.families.values import measure_election, measure_families
from dfo_apis.search.models.parts.asked import (
    AskedMeasure,
    PartAsked,
)
from dfo_apis.search.models.parts.assumption import (
    Assumption,
)
from dfo_apis.search.models.response import (
    DefinitePart,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
)
from dfo_apis.search.scope.axes.region import policy_members, published_residuals
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A_INCLUSIVE
from dfo_data_tools.indexes.code_index.model.shared import get_index, per_index
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.platform.runtime.lru_memo import LruMemo
from search.engine import core as search_core
from search.engine.sources import mint as mint_module
from search.engine.sources.mint import (
    GreyedSource,
    MintedSource,
    PartOrigin,
    SourceOffer,
    mint_sources,
)
from tests.apis.search.support._described import described
from tests.apis.search.support._fake_coverage import CoverageRow, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._reading import date, entity
from tests.apis.search.test_aid_dataset_bind_e2e import arcs
from tests.apis.search.test_composite_resubmit_mint import dac2a as _dac2a_resubmits
from tests.apis.search.test_dac2a_destination_populations import IMPUTED_ONLY
from tests.apis.search.test_dac2a_destination_populations import base_identity as _dac2a_france
from tests.apis.search.test_iati_dataset import (
    CRS,
    CRS_DISBURSEMENTS,
    DAC2A,
    DAC2A_NET_ODA,
    FCDO,
    FCDO_PARTY,
    GBR,
    IATI,
    IATI_DISBURSEMENTS,
    KEN,
    UGA,
    DefaultSeatLLM,
    _extender_release,  # noqa: F401  # autouse fixture
    listing,  # noqa: F401  # fixture
    resolve,
    role_names,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)

_DAC1 = "provenance/OECDDAC1"
_DAC2B = "provenance/OECDDAC2B"
_FRA = "country/FRA"
DAC2A_GROSS_ODA = "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal"
_DAC2A_HUMANITARIAN = "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType216_Nominal"
_DAC2A_GRANTS = (
    "Amount_FinancialFlow_Gross_Disbursement_DACTypeOfFinanceGrants_DAC2aAidType201_Nominal"
)
_CRS_EMERGENCY = "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow21_CRSTypeOfFinance110_CRSPurposeCode720_Nominal"
_CRS_RECONSTRUCTION = "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow21_CRSTypeOfFinance421_CRSPurposeCode730_Nominal"
_HUMANITARIAN_PURPOSES = ["CRSPurposeCode720", "CRSPurposeCode730", "CRSPurposeCode740"]
YEARS = [2022, 2023, 2024, 2025]
TO_KENYA = entity("Kenya", "destination")
_FROM_THE_UK = entity("the UK", "origin")
IN_2024 = date("point", "2024")
LATEST = date("latest")
MEMBERS = (
    DAC2A_NET_ODA,
    DAC2A_GROSS_ODA,
    _DAC2A_HUMANITARIAN,
    _DAC2A_GRANTS,
    CRS_DISBURSEMENTS,
    _CRS_EMERGENCY,
    _CRS_RECONSTRUCTION,
    IATI_DISBURSEMENTS,
)


FACETS = {
    "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
    "crs": FacetMetadata(provenance_id=CRS, unit="USD"),
    "fcdo": FacetMetadata(provenance_id=FCDO, unit="USD"),
}


@pytest.fixture
def _coverage(_extender_release: None, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    rows: list[CoverageRow] = [
        (DAC2A_NET_ODA, "dac2a", GBR, KEN, YEARS),
        (DAC2A_NET_ODA, "dac2a", _FRA, KEN, YEARS),
        (DAC2A_GROSS_ODA, "dac2a", GBR, KEN, YEARS),
        (_DAC2A_HUMANITARIAN, "dac2a", GBR, KEN, YEARS),
        (_DAC2A_GRANTS, "dac2a", GBR, KEN, YEARS),
        (CRS_DISBURSEMENTS, "crs", GBR, KEN, YEARS),
        (_CRS_EMERGENCY, "crs", GBR, KEN, YEARS),
        (_CRS_RECONSTRUCTION, "crs", GBR, KEN, YEARS),
        (IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, KEN, YEARS),
        (IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, UGA, YEARS),
    ]
    patch_coverage(monkeypatch, rows, role_names=role_names(MEMBERS), facet_metadata=FACETS)


def minted_graph(
    variable: str, *recalled: str, also: Mapping[str, Sequence[str]] | None = None
) -> FakeGraph:
    index = get_index()
    held = {
        row.dcid for row in index.statvars if DAC2A in row.datasets or _DAC2B in row.datasets
    } | set(MEMBERS)
    return FakeGraph(
        nodes={
            KEN: {"label": "Kenya", "type": "Country"},
            UGA: {"label": "Uganda", "type": "Country"},
            GBR: {"label": "United Kingdom", "type": "Country"},
            _FRA: {"label": "France", "type": "Country"},
            FCDO_PARTY: {"label": "FCDO", "type": "GovernmentOrganization"},
            **{
                dcid: {"label": dcid, "type": "StatisticalVariable", "arcs": arcs(dcid)}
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
        resolve={"Kenya": KEN, "Uganda": UGA, "the UK": GBR, "France": _FRA},
    )


def _snapshot():
    return search_core.get_coverage_service().snapshot()


def asked_part(variable: str, date: dict, entities: Sequence[dict], *recalled: str) -> DefinitePart:
    llm = DefaultSeatLLM(variable, date=date, entities=tuple(entities))
    cues = {"origin": "from", "destination": "to"}
    places = " ".join(f"{cues[e['role']]} {e['text']}" for e in entities)
    year = f" in {date['start']}" if date["kind"] == "point" else ""
    response = resolve(f"{variable} {places}{year}", llm, minted_graph(variable, *recalled))
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


def _origin(part: DefinitePart) -> PartOrigin:
    assert part.asked is not None
    return PartOrigin(
        identity=part.spec.definition.identity,
        entity_groups=part.spec.resolved.entity_groups,
        assumptions=part.assumptions,
        asked=part.asked,
    )


def _described(identity: BaseIdentity) -> DefinitePart:
    part = described(
        identity,
        graph=minted_graph("ODA"),
        llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(part, DefinitePart), part
    return part


def _posted_origin(document: dict, *, elected: Iterable[str] = ()) -> PartOrigin:
    part = _described(BaseIdentity.model_validate(document))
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


def dac2a(code: str, *, finance: bool = False) -> dict:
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
        "entities": {"origin": [GBR], "destination": [KEN]},
        "requested_window": {"kind": "range", "start_year": 2024, "end_year": 2024},
        "facets": {"provenance": {"state": "value", "ref": DAC2A}},
    }
    if finance:
        document["slots"].append({"property": "dacTypeOfFinance", "binding": {"state": "unbound"}})
    return document


def _menu(origin: PartOrigin) -> tuple[MintedSource, ...]:
    return mint_sources(origin, identity_version="spec1", coverage=_snapshot())


def _offers(menu: Sequence[MintedSource]) -> dict[str, SourceOffer]:
    return {row.dataset: row for row in menu if isinstance(row, SourceOffer)}


def _greyed(menu: Sequence[MintedSource]) -> dict[str, str]:
    return {row.dataset: row.reason for row in menu if isinstance(row, GreyedSource)}


def _slots(offer: SourceOffer) -> dict[str, object]:
    out: dict[str, object] = {}
    for slot in offer.identity.model_dump(mode="json")["slots"]:
        binding = slot["binding"]
        if binding["state"] == "value":
            out[slot["property"]] = binding["ref"]
        elif binding["state"] == "set":
            out[slot["property"]] = sorted(binding["refs"])
    return out


def _asked_oda(date: dict = IN_2024, *entities: dict) -> PartOrigin:
    return _origin(
        asked_part("ODA", date, entities or (TO_KENYA,), DAC2A_NET_ODA, IATI_DISBURSEMENTS)
    )


def crs_humanitarian() -> dict:
    document = dac2a("DAC2aAidType216")
    document["slots"] = [
        {"property": "crsCooperationModality", "binding": {"state": "unbound"}},
        {"property": "crsPurpose", "binding": {"state": "set", "refs": _HUMANITARIAN_PURPOSES}},
        {"property": "crsTypeOfFinance", "binding": {"state": "unbound"}},
        {"property": "crsTypeOfFlow", "binding": {"state": "unbound"}},
        *document["slots"][1:],
    ]
    document["facets"] = {"provenance": {"state": "value", "ref": CRS}}
    return document


def iati_disbursements() -> dict:
    document = crs_humanitarian()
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
    document["entities"] = {"destination": [KEN]}
    del document["facets"]
    return document


_MEASURE = ("financialFlowType", "nettingBasis")

_ORIGINS = {
    "oda-to-kenya": lambda: _asked_oda(),
    "oda-to-kenya-latest": lambda: _asked_oda(LATEST),
    "oda-from-the-uk-to-kenya": lambda: _asked_oda(IN_2024, _FROM_THE_UK, TO_KENYA),
    "net-oda-to-kenya": lambda: _origin(
        asked_part("net ODA", IN_2024, (TO_KENYA,), DAC2A_NET_ODA, IATI_DISBURSEMENTS)
    ),
    "basic-nutrition-aid-to-kenya": lambda: _origin(
        asked_part(
            "basic nutrition aid", IN_2024, (TO_KENYA,), CRS_DISBURSEMENTS, IATI_DISBURSEMENTS
        )
    ),
    "dac2a-humanitarian": lambda: _posted_origin(dac2a("DAC2aAidType216"), elected=_MEASURE),
    "crs-humanitarian": lambda: _posted_origin(crs_humanitarian(), elected=_MEASURE),
    "iati-disbursements-to-kenya": lambda: _posted_origin(iati_disbursements(), elected=_MEASURE),
    "dac2a-oda-grants": lambda: _posted_origin(
        dac2a("DAC2aAidType201", finance=True), elected=_MEASURE
    ),
}


_OFFERED = {
    "oda-to-kenya": [DAC2A, IATI],
    "oda-to-kenya-latest": [DAC2A, IATI],
    "oda-from-the-uk-to-kenya": [DAC2A, IATI],
    "net-oda-to-kenya": [DAC2A],
    "basic-nutrition-aid-to-kenya": [CRS, IATI],
    "dac2a-humanitarian": [CRS, DAC2A],
    "crs-humanitarian": [CRS, DAC2A],
    "iati-disbursements-to-kenya": [CRS, DAC2A, IATI],
    "dac2a-oda-grants": [CRS, DAC2A, IATI],
}


@pytest.mark.parametrize("name", list(_ORIGINS))
def test_every_offer_answers_the_spec_and_measure_it_names(name: str):
    origin = _ORIGINS[name]()
    menu = _menu(origin)
    offers = _offers(menu)
    assert sorted(offers) == sorted(_OFFERED[name])
    assert [row.dataset for row in menu] == [CRS, _DAC1, DAC2A, _DAC2B, IATI]

    _assert_offers_answer(offers)
    (home,) = (offer for offer in offers.values() if offer.origin)
    assert home.spec_id == _described(home.served).spec.spec_id
    assert home.identity == origin.identity


def _assert_offers_answer(offers: Mapping[str, SourceOffer]) -> None:
    for dataset, offer in offers.items():
        spec = _described(offer.served).spec
        assert spec.spec_id == offer.spec_id, dataset
        assert spec.resolved.measure_label == offer.measure_label, dataset
        download, headline = spec.resolved.download, spec.resolved.headline
        assert download is not None and download.window is not None, dataset
        assert (download.window.start_year, download.window.end_year) == offer.years, dataset
        assert (None if headline is None else headline.series) == offer.series, dataset


def test_a_latest_row_states_the_one_year_its_request_answers(monkeypatch: pytest.MonkeyPatch):
    """Each purpose elected alone would read 2025 for one series, but the answer elects one year
    over all four, and 2025 is under half as full as 2024.
    """
    patch_coverage(
        monkeypatch,
        [
            (_CRS_EMERGENCY, "crs", GBR, KEN, [2023, 2024, 2025]),
            (_CRS_EMERGENCY, "crs", _FRA, KEN, [2023, 2024]),
            (_CRS_RECONSTRUCTION, "crs", GBR, KEN, [2023, 2024]),
            (_CRS_RECONSTRUCTION, "crs", _FRA, KEN, [2023, 2024]),
        ],
        role_names=role_names(MEMBERS),
        facet_metadata=FACETS,
    )
    document = crs_humanitarian()
    document["entities"] = {"destination": [KEN]}
    document["requested_window"] = {"kind": "latest"}
    origin = _posted_origin(document, elected=_MEASURE)

    offers = _offers(_menu(origin))

    home = offers[CRS]
    assert (home.years, home.series) == ((2024, 2024), 4)
    _assert_offers_answer({CRS: home})


def test_humanitarian_aid_translates_between_the_crs_purposes_and_dac2a_216():
    from_dac2a = _menu(_posted_origin(dac2a("DAC2aAidType216"), elected=_MEASURE))
    from_crs = _menu(_posted_origin(crs_humanitarian(), elected=_MEASURE))

    assert _slots(_offers(from_dac2a)[CRS])["crsPurpose"] == _HUMANITARIAN_PURPOSES
    assert _slots(_offers(from_crs)[DAC2A])["dac2aAidType"] == "DAC2aAidType216"
    # DAC2a has ODA alone, and the CRS's humanitarian purposes count every flow.
    assert _offers(from_dac2a)[CRS].caveats == ("concept_broader",)
    for menu in (from_dac2a, from_crs):
        assert _greyed(menu)[_DAC1] == "role_not_published"
        assert _greyed(menu)[_DAC2B] == "no_counterpart"


def test_an_elected_measure_falls_to_the_targets_default_and_a_named_one_greys():
    elected = _menu(_asked_oda())
    named = _menu(
        _origin(asked_part("net ODA", IN_2024, (TO_KENYA,), DAC2A_NET_ODA, IATI_DISBURSEMENTS))
    )

    offer = _offers(elected)[IATI]
    assert (offer.measure_differs, offer.caveats) == (True, ("overlapping_reporters",))
    assert _greyed(named)[IATI] == "measure_not_published"
    assert _greyed(elected)[_DAC2B] == _greyed(named)[_DAC2B] == "no_counterpart"


def test_oda_grants_read_in_the_crs_as_two_code_systems():
    offer = _offers(
        _menu(_posted_origin(dac2a("DAC2aAidType201", finance=True), elected=_MEASURE))
    )[CRS]

    slots = _slots(offer)
    assert (slots["crsTypeOfFlow"], slots["crsTypeOfFinance"]) == (
        "CRSTypeOfFlow10",
        "CRSTypeOfFinance100",
    )
    assert offer.caveats == ("concept_narrower",)


def test_a_table_holding_one_flow_scope_is_narrower_than_an_open_answer():
    offers = _offers(_menu(_ORIGINS["iati-disbursements-to-kenya"]()))

    assert offers[DAC2A].caveats == ("concept_narrower",)
    assert _slots(offers[DAC2A])["dac2aAidType"] == "DAC2aAidType206"
    assert offers[DAC2A].identity.facets == {
        "provenance": IdentityBindingValue(ref="provenance/ONEDAC2aBilateral")
    }
    assert offers[CRS].caveats == ()
    assert "crsTypeOfFlow" not in _slots(offers[CRS])


def test_a_target_whose_rows_hold_no_code_on_a_bound_system_greys(
    monkeypatch: pytest.MonkeyPatch,
):
    """Without this, a row would read IATI's every purpose and answer its total."""
    built = mint_module.target_rows

    def without_purposes(index, quantity, dataset):
        held = built(index, quantity, dataset)
        if dataset != IATI:
            return held
        return dataclasses.replace(
            held,
            by_code={k: v for k, v in held.by_code.items() if k != "crsPurpose"},
            holding={k: v for k, v in held.holding.items() if k != "crsPurpose"},
            families=tuple((props - {"crsPurpose"}, rows) for props, rows in held.families),
        )

    origin = _ORIGINS["basic-nutrition-aid-to-kenya"]()
    assert IATI in _offers(_menu(origin))
    monkeypatch.setattr(mint_module, "target_rows", without_purposes)

    menu = _menu(origin)

    assert _greyed(menu)[IATI] == "not_declared"
    assert CRS in _offers(menu)


@pytest.mark.parametrize("include", [None, ["partial"]], ids=["none", "partial"])
def test_a_latest_answer_mints_the_latest_year_with_its_held_back_years(
    include: list[str] | None,
):
    origin = _ORIGINS["oda-to-kenya-latest"]()
    window = origin.identity.requested_window.model_copy(update={"include": include})
    origin = dataclasses.replace(
        origin, identity=origin.identity.model_copy(update={"requested_window": window})
    )

    offers = _offers(_menu(origin))

    for dataset, offer in offers.items():
        if offer.origin:
            continue
        posted = offer.identity.requested_window
        assert (posted.kind, posted.include) == ("latest", include), dataset


def _usd_pinned(start: int) -> dict:
    document = dac2a("DAC2aAidType206")
    document["facets"]["unit"] = {"state": "value", "ref": "USD"}
    document["requested_window"] = {"kind": "range", "start_year": start, "end_year": 2024}
    return document


@pytest.mark.parametrize(
    ("start", "held", "row"),
    [
        pytest.param(2024, {"fcdo-eur": YEARS}, "facet_not_available", id="euros-alone"),
        pytest.param(
            2022, {"fcdo": [2022, 2023], "fcdo-eur": YEARS}, (2022, 2023), id="dollars-to-2023"
        ),
    ],
)
def test_a_row_counts_the_series_its_facet_pins_admit(
    start: int,
    held: Mapping[str, Sequence[int]],
    row: str | tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
):
    patch_coverage(
        monkeypatch,
        [
            (DAC2A_GROSS_ODA, "dac2a", GBR, KEN, YEARS),
            *((IATI_DISBURSEMENTS, facet, FCDO_PARTY, KEN, years) for facet, years in held.items()),
        ],
        role_names=role_names(MEMBERS),
        facet_metadata={**FACETS, "fcdo-eur": FacetMetadata(provenance_id=FCDO, unit="EUR")},
    )

    menu = _menu(_posted_origin(_usd_pinned(start), elected=_MEASURE))

    if isinstance(row, str):
        assert _greyed(menu)[IATI] == row
        return
    offer = _offers(menu)[IATI]
    assert offer.years == row
    clicked = _described(offer.served)
    window = clicked.spec.resolved.download.window  # type: ignore[union-attr]
    assert window is not None and (window.start_year, window.end_year) == row


_DAC1_ODA = "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType1010_Nominal"


def test_a_breakdown_the_question_asks_for_greys_a_dataset_without_it(
    monkeypatch: pytest.MonkeyPatch,
):
    patch_coverage(
        monkeypatch,
        [
            (DAC2A_GROSS_ODA, "dac2a", GBR, KEN, YEARS),
            (_DAC1_ODA, "dac1", GBR, ABSENT_ENTITY, YEARS),
        ],
        role_names={
            **role_names(MEMBERS),
            _DAC1_ODA: RoleNames(donor="financingProvider", recipient=None),
        },
        facet_metadata={**FACETS, "dac1": FacetMetadata(provenance_id=_DAC1, unit="USD")},
    )
    document = {**dac2a("DAC2aAidType206"), "entities": {"origin": [GBR]}}
    document["open_roles"] = ["destination"]
    asked = _posted_origin(document, elected=_MEASURE)
    filled = dataclasses.replace(
        asked,
        assumptions=[Assumption(kind="open_role", binding_ref="where:", text="every recipient")],
    )

    assert asked.assumptions == []
    assert _greyed(_menu(asked))[_DAC1] == "role_not_published"
    offer = _offers(_menu(filled))[_DAC1]
    assert offer.identity.open_roles is None
    assert offer.identity.entities == {"origin": [GBR]}


def test_a_composite_row_counts_the_series_its_components_serve(monkeypatch: pytest.MonkeyPatch):
    (part,) = [_dac2a_resubmits(monkeypatch, _dac2a_france(DAC2A_INCLUSIVE), held=IMPUTED_ONLY)()]
    assert part.asked is not None and part.spec.resolved.headline is not None

    (home,) = (row for row in _menu(_origin(part)) if isinstance(row, SourceOffer) and row.origin)

    assert home.series == part.spec.resolved.headline.series == 3
    download = part.spec.resolved.download
    assert download is not None and download.window is not None
    assert home.years == (download.window.start_year, download.window.end_year)


def test_a_second_mint_reads_what_the_release_holds_from_its_memos(
    monkeypatch: pytest.MonkeyPatch,
):
    origin = _ORIGINS["oda-to-kenya"]()
    monkeypatch.setattr(mint_module, "_TARGET_ROWS", weakref.WeakKeyDictionary())
    monkeypatch.setattr(measure_families, "served_cache", {})
    monkeypatch.setattr(measure_election, "served_cache", {})
    monkeypatch.setattr(
        measure_families,
        "held_codes_memo",
        per_index(lambda _index: LruMemo(measure_families.HELD_CODES_SIZE)),
    )
    built: list[str] = []

    def counting(module: object, name: str) -> None:
        build = getattr(module, name)

        def counted(*args: object, **kwargs: object) -> object:
            built.append(name)
            return build(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    counting(mint_module, "build_target_rows")
    counting(measure_election, "antichain_minimal_rows")
    counting(measure_families, "rows_held_codes")

    first = _menu(origin)
    assert sorted(set(built)) == ["antichain_minimal_rows", "build_target_rows", "rows_held_codes"]
    assert built.count("build_target_rows") == 4  # CRS, DAC1, DAC2b and IATI
    built.clear()
    assert _menu(origin) == first
    assert built == []
    measure_families.clear_family_memo()
    assert _menu(origin) == first
    assert "rows_held_codes" in built


def test_a_row_that_fails_to_mint_leaves_the_others(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    origin = _ORIGINS["oda-to-kenya"]()
    mint = mint_module._mint

    def failing(context, target):
        if target == IATI:
            raise ValueError("a defect minting IATI")
        return mint(context, target)

    monkeypatch.setattr(mint_module, "_mint", failing)

    menu = _menu(origin)

    assert [row.dataset for row in menu] == [CRS, _DAC1, DAC2A, _DAC2B, IATI]
    assert _greyed(menu)[IATI] == "mint_failed"
    assert sorted(_offers(menu)) == [DAC2A]
    (record,) = [r for r in caplog.records if r.name == mint_module.__name__]
    assert record.args == (IATI, identity_spec_id(origin.identity))


def test_a_regions_total_reads_in_the_crs_as_every_place_of_the_region():
    index = get_index()
    places = sorted(policy_members("africa"))
    assert not index.parties["country/ESH"].publishes("destination", (CRS,))
    group = EntityGroup(ref="africa", label="Africa", total="DACAfrica", members=places)
    document = {**dac2a("DAC2aAidType240"), "entities": {"destination": ["DACAfrica"]}}
    origin = PartOrigin(
        identity=BaseIdentity.model_validate(document),
        entity_groups={"destination": group},
        assumptions=[],
        asked=PartAsked(measure=[], window="named"),
    )
    context = SimpleNamespace(index=index, origin=origin)

    read = mint_module._parties(context, CRS, frozenset({"destination"}))

    assert isinstance(read, tuple), read
    entities, _open, _leaves_out = read
    residuals = published_residuals(index.parties["DACAfrica"], datasets=(CRS,), index=index)
    assert residuals
    assert entities == {"destination": sorted([*places, *residuals])}


def test_the_least_developed_countries_total_reads_in_the_crs_as_its_members_and_says_so():
    index = get_index()
    ldcs = sorted(policy_members("groups/UN.LDC"))
    total = "UNLeastDevelopedCountries"
    group = EntityGroup(ref="groups/UN.LDC", label="LDCs", total=total, members=ldcs)
    document = {**dac2a("DAC2aAidType240"), "entities": {"destination": [total]}}
    origin = PartOrigin(
        identity=BaseIdentity.model_validate(document),
        entity_groups={"destination": group},
        assumptions=[],
        asked=PartAsked(measure=[], window="named"),
    )
    context = SimpleNamespace(index=index, origin=origin)

    read = mint_module._parties(context, CRS, frozenset({"destination"}))

    assert isinstance(read, tuple), read
    entities, _open, leaves_out_parties = read
    assert entities == {"destination": ldcs}
    assert leaves_out_parties
