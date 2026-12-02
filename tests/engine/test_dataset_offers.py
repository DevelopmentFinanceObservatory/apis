"""An answer offers the datasets the code index declares equivalent to its own
(`code_index.types.Quantity`, `region.dataset_offers`).

The fixture index declares the CRS, DAC1, DAC2a, DAC2b and IATI equivalent. Each test reads it
under the release `test_iati_dataset` binds, whose IATI rows declare `financingExtender` with
the FCDO under the United Kingdom, and a coverage snapshot of its own. The snapshot holds
DAC2a's net ODA from the UK and France to Kenya and its gross ODA from the UK, the CRS's gross
basic nutrition disbursements from the UK to Kenya, and the FCDO's IATI disbursements of the
same purpose to Kenya and Uganda. The bind elects the
first table other than IATI its menu seats (`_DefaultSeatLLM`), as the default answer does.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Sequence

import pytest

from code_index.loader import parse_index
from code_index.query import IndexFamily
from code_index.shared import get_index
from search.engine import fanout
from search.engine.clients.graph import equivalent_families, late_families_of
from search.engine.extract import ExtractedDate, ExtractedEntity
from search.engine.region.result import DatasetOffer, RegionResult
from search.models import DefinitePart, ResolveRequest
from series_coverage.schema import FacetMetadata
from tests.engine._fake_coverage import CoverageRow, patch_coverage
from tests.engine._fake_sdmx import FakeSdmxClient
from tests.engine._harness import offline_resolve
from tests.engine.test_aid_dataset_bind_e2e import _arcs, _name_dataset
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
    _INDEX_FIXTURE,
    _KEN,
    _UGA,
    _DefaultSeatLLM,
    _extender_release,  # noqa: F401  # autouse fixture
    _resolve,
    _role_names,
    listing,  # noqa: F401  # fixture
)
from tests.fixtures import FakeGraph

_FRA = "country/FRA"
_DAC2A_GROSS_ODA = "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal"
_YEARS = [2022, 2023, 2024, 2025]
_TO_KENYA = ExtractedEntity(text="Kenya", span="Kenya", role="recipient", cue="to")
_TO_UGANDA = ExtractedEntity(text="Uganda", span="Uganda", role="recipient", cue="to")
_FROM_FRANCE = ExtractedEntity(text="France", span="France", role="source", cue="from")
_FROM_THE_UK = ExtractedEntity(text="the UK", span="the UK", role="source", cue="from")


@pytest.fixture(autouse=True)
def _coverage(_extender_release: None, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    _patch(monkeypatch)


def _patch(monkeypatch: pytest.MonkeyPatch, iati_years: Sequence[int] = _YEARS) -> None:
    """DAC2a's net ODA from the UK and France to Kenya and its gross ODA from the UK, the CRS's
    gross disbursements from the UK to Kenya, and the FCDO's IATI disbursements to Kenya and
    Uganda in `iati_years`."""
    rows: list[CoverageRow] = [
        (_DAC2A_NET_ODA, "dac2a", _GBR, _KEN, _YEARS),
        (_DAC2A_NET_ODA, "dac2a", _FRA, _KEN, _YEARS),
        (_DAC2A_GROSS_ODA, "dac2a", _GBR, _KEN, _YEARS),
        (_CRS_DISBURSEMENTS, "crs", _GBR, _KEN, _YEARS),
        (_IATI_DISBURSEMENTS, "fcdo", _FCDO_PARTY, _KEN, iati_years),
        (_IATI_DISBURSEMENTS, "fcdo", _FCDO_PARTY, _UGA, iati_years),
    ]
    patch_coverage(
        monkeypatch,
        rows,
        role_names=_role_names(
            [_DAC2A_NET_ODA, _DAC2A_GROSS_ODA, _CRS_DISBURSEMENTS, _IATI_DISBURSEMENTS]
        ),
        facet_metadata={
            "dac2a": FacetMetadata(provenance_id=_DAC2A, unit="USD"),
            "crs": FacetMetadata(provenance_id=_CRS, unit="USD"),
            "fcdo": FacetMetadata(provenance_id=_FCDO, unit="USD"),
        },
    )


def _regions(monkeypatch: pytest.MonkeyPatch) -> list[RegionResult]:
    """The result each part's resolution returns, in order."""
    results: list[RegionResult] = []
    resolve = fanout.resolve_variable

    async def recording(*args, **kwargs) -> RegionResult:
        result = await resolve(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(fanout, "resolve_variable", recording)
    return results


def _graph(variable: str, *members: str) -> FakeGraph:
    """A graph holding `members` in recall order for `variable`, with Kenya, Uganda, the UK
    and France resolving."""
    return FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            _UGA: {"label": "Uganda", "type": "Country"},
            _GBR: {"label": "United Kingdom", "type": "Country"},
            _FRA: {"label": "France", "type": "Country"},
            **{
                dcid: {"label": dcid, "type": "StatisticalVariable", "arcs": _arcs(dcid)}
                for dcid in members
            },
        },
        detect={
            variable: {
                "svs": list(members),
                "cosine_scores": [0.9 - 0.05 * rank for rank in range(len(members))],
            }
        },
        resolve={"Kenya": _KEN, "Uganda": _UGA, "the UK": _GBR, "France": _FRA},
    )


def _offers(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    *members: str,
    entities: tuple[ExtractedEntity, ...] = (_TO_KENYA,),
    year: str = "2024",
) -> tuple[RegionResult, tuple[DatasetOffer, ...]]:
    """The one part's result for "`variable` ... in `year`" and the offers it carries, read
    from a graph holding `members` in recall order, with France resolving too."""
    regions = _regions(monkeypatch)
    llm = _DefaultSeatLLM(variable, date=ExtractedDate(kind="point", start=year), entities=entities)
    places = " ".join(f"{entity.cue} {entity.text}" for entity in entities)
    _resolve(f"{variable} {places} in {year}", llm, _graph(variable, *members))
    (result,) = regions
    return result, result.dataset_offers


def _summary(offers: Sequence[DatasetOffer]) -> list[tuple[str, bool, tuple[int, ...]]]:
    return [(offer.dataset, offer.measure_differs, offer.years) for offer in offers]


@pytest.mark.usefixtures("listing")
def test_a_dac2a_recipient_answer_offers_the_crs_and_iati_in_rank_order(
    monkeypatch: pytest.MonkeyPatch,
):
    """ "ODA to Kenya in 2024" answers from DAC2a's net ODA. "ODA" reads the CRS flow type 10
    in the CRS's and IATI's codes, and each holds 2024 at Kenya on its gross disbursements,
    so both are offered on a measure differing from the answer's. The DAC's official donors
    DAC2a binds on the open provider side are not carried over."""
    result, offers = _offers(monkeypatch, "ODA", _DAC2A_NET_ODA, _IATI_DISBURSEMENTS)

    assert result.status == "definite"
    assert _summary(offers) == [(_CRS, True, (2024,)), (_IATI, True, (2024,))]


@pytest.mark.usefixtures("listing")
def test_a_sector_answer_offers_iati_and_not_dac2a(monkeypatch: pytest.MonkeyPatch):
    """ "Basic nutrition aid" answers from the CRS. IATI declares the CRS purpose and holds
    basic nutrition at Kenya, on the answer's own gross disbursements. DAC2a reads no code
    for "basic nutrition", so it is not offered, though it holds gross ODA at Kenya in 2024."""
    result, offers = _offers(
        monkeypatch, "basic nutrition aid", _CRS_DISBURSEMENTS, _IATI_DISBURSEMENTS
    )

    assert result.status == "definite"
    assert _summary(offers) == [(_IATI, False, (2024,))]


@pytest.mark.usefixtures("listing")
def test_net_named_offers_no_table_without_net_series(monkeypatch: pytest.MonkeyPatch):
    """ "Net ODA" names the netting basis. IATI's rows are all gross, and the CRS holds no net
    series at Kenya, so neither is offered."""
    result, offers = _offers(monkeypatch, "net ODA", _DAC2A_NET_ODA, _IATI_DISBURSEMENTS)

    assert result.status == "definite"
    assert offers == ()


@pytest.mark.usefixtures("listing")
@pytest.mark.parametrize(
    ("donor", "offered"),
    [(_FROM_THE_UK, [_IATI]), (_FROM_FRANCE, [])],
    ids=["uk-through-the-fcdo", "france"],
)
def test_a_named_donor_is_read_through_its_closure_within_the_offered_dataset(
    monkeypatch: pytest.MonkeyPatch, donor: ExtractedEntity, offered: list[str]
):
    """IATI holds the UK's aid to Kenya under the FCDO, which sits below the UK, and no
    series from France. The CRS holds the UK's gross disbursements alone."""
    result, offers = _offers(
        monkeypatch, "ODA", _DAC2A_NET_ODA, _IATI_DISBURSEMENTS, entities=(donor, _TO_KENYA)
    )

    assert result.status == "definite"
    expected = [_CRS, *offered] if donor is _FROM_THE_UK else offered
    assert [offer.dataset for offer in offers] == expected


@pytest.mark.usefixtures("listing")
def test_a_year_the_offered_dataset_does_not_hold_offers_nothing(
    monkeypatch: pytest.MonkeyPatch,
):
    """IATI holds Kenya from 2023, so "ODA to Kenya in 2022" offers the CRS alone."""
    _patch(monkeypatch, iati_years=[2023, 2024, 2025])

    _result, offers = _offers(monkeypatch, "ODA", _DAC2A_NET_ODA, _IATI_DISBURSEMENTS, year="2022")

    assert [offer.dataset for offer in offers] == [_CRS]


@pytest.mark.usefixtures("listing")
def test_a_named_source_offers_nothing(monkeypatch: pytest.MonkeyPatch):
    """A part naming DAC2a asks for that table, so its answer offers no other."""
    _name_dataset(monkeypatch, _DAC2A)

    result, offers = _offers(monkeypatch, "ODA", _DAC2A_NET_ODA, _IATI_DISBURSEMENTS)

    assert result.status == "definite"
    assert offers == ()


@pytest.mark.usefixtures("listing")
def test_a_no_observations_answer_offers_the_dataset_holding_the_place(
    monkeypatch: pytest.MonkeyPatch,
):
    """DAC2a holds no ODA to Uganda, in a year it holds elsewhere, so the part finds no
    observations and no second pass runs. IATI holds the FCDO's disbursements to Uganda in
    2024 and is offered beside the no-data answer."""
    result, offers = _offers(
        monkeypatch, "ODA", _DAC2A_NET_ODA, _IATI_DISBURSEMENTS, entities=(_TO_UGANDA,)
    )

    assert (result.status, result.no_data_reason) == ("no_data", "no_observations")
    assert _summary(offers) == [(_IATI, True, (2024,))]


@pytest.mark.usefixtures("listing")
def test_a_defaulted_answer_offers_nothing(monkeypatch: pytest.MonkeyPatch):
    """ "ODA to Kenya in 2026" answers from IATI's pass after DAC2a's last year. That answer
    is not our pass's reading, so it carries no offers."""
    _patch(monkeypatch, iati_years=[*_YEARS, 2026])

    result, offers = _offers(monkeypatch, "ODA", _DAC2A_NET_ODA, _IATI_DISBURSEMENTS, year="2026")

    assert result.status == "definite"
    assert "dataset_defaulted" in {fact.code for fact in result.inferred_facts}
    assert offers == ()


def _families_on(dataset: str) -> list[IndexFamily]:
    index = get_index()
    return [
        family
        for families in index.families_by_five_tuple.values()
        for family in families
        if dataset in family.datasets
    ]


def test_every_equivalent_dataset_shares_a_five_tuple_with_another():
    """Each dataset of each declared quantity publishes a family with an equivalent family
    on its five-tuple in the recorded index (`equivalent_families`)."""
    index = get_index()
    assert index.quantities
    for quantity in index.quantities:
        for dataset in quantity.datasets:
            assert any(
                equivalent_families(family, index=index) for family in _families_on(dataset)
            ), dataset


def _document() -> dict:
    with gzip.open(_INDEX_FIXTURE) as handle:
        return json.load(handle)


def test_the_late_family_reads_no_quantity_declaration():
    """IATI's gross disbursements answer after the CRS's years whether or not the index
    declares a quantity holding both."""
    index = get_index()
    crs = index.family_by_dcid[_CRS_DISBURSEMENTS]
    assert [family.datasets for family in late_families_of(crs, index=index)] == [(_IATI,)]

    undeclared = parse_index(_document(), source="fixture", quantities=())
    assert undeclared.quantities == ()
    crs = undeclared.family_by_dcid[_CRS_DISBURSEMENTS]
    assert [family.datasets for family in late_families_of(crs, index=undeclared)] == [(_IATI,)]


@pytest.mark.usefixtures("listing")
@pytest.mark.parametrize(
    ("variable", "members", "entities", "offered"),
    [
        (
            "ODA",
            (_DAC2A_NET_ODA, _IATI_DISBURSEMENTS, _CRS_DISBURSEMENTS),
            (_TO_KENYA,),
            [_CRS, _IATI],
        ),
        (
            "basic nutrition aid",
            (_CRS_DISBURSEMENTS, _IATI_DISBURSEMENTS),
            (_TO_KENYA,),
            [_IATI],
        ),
        ("ODA", (_DAC2A_NET_ODA, _IATI_DISBURSEMENTS), (_TO_UGANDA,), [_IATI]),
    ],
    ids=["dac2a-answer", "crs-answer", "no-observations"],
)
def test_an_offer_names_the_measure_its_posted_input_answers_on(
    variable: str,
    members: tuple[str, ...],
    entities: tuple[ExtractedEntity, ...],
    offered: list[str],
):
    """Each offer's input, posted unchanged through the dataset_resubmit door, answers on
    the measure the offer names. The graph of "ODA to Kenya" holds the CRS series too, which
    the re-ask within the CRS recalls."""
    date = ExtractedDate(kind="point", start="2024")
    graph = _graph(variable, *members)
    places = " ".join(f"{entity.cue} {entity.text}" for entity in entities)
    response = _resolve(
        f"{variable} {places} in 2024",
        _DefaultSeatLLM(variable, date=date, entities=entities),
        graph,
    )
    (part,) = response.parts
    assert [option.dataset.ref for option in part.dataset_options] == offered

    for option in part.dataset_options:
        reask = offline_resolve(
            ResolveRequest(input=option.input),
            graph=graph,
            llm=_DefaultSeatLLM(variable, date=date, entities=entities),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )
        (answer,) = reask.parts
        assert isinstance(answer, DefinitePart), (option.dataset.ref, answer)
        assert answer.spec.resolved.measure_label == option.measure_label, option.dataset.ref
