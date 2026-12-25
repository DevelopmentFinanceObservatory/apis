"""House policies: fact extraction, the part's context, the eight policies and the tie-break."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest

from dfo_apis.search.binding.binders.house_policy import (
    Context,
    PolicyName,
    PolicyPool,
    ShapeFacts,
    apply_house_policies,
    apply_policy,
    chooses_on,
    context_of,
    shape_facts,
)
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.models.doors.request import Operation
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.reading.frame import Frame, FrameNormalisation, Stated, door_frame
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.scope.axes.basis import elect_basis, elect_part_basis
from dfo_data_tools.indexes.code_index.model.scope_conventions import OECD_HEADLINE, PartShape
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import HouseDefaultCase
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_AUDIT_CASES = Path(__file__).parents[4] / "fixtures" / "house_policy" / "policy_audit_cases.json"

_CASE_SYSTEMS: Mapping[str, HouseDefaultCase] = {"purposeCode": "sector"}
_WANTED: Mapping[HouseDefaultCase, str] = {
    "sector": "provenance/Sector",
    "recipient": "provenance/Recipient",
    "donor": "provenance/Donor",
}


# The dataset each kind of question's measure basis convention reads.
_CONVENTION_DATASETS: Mapping[HouseDefaultCase, str] = {
    "sector": "provenance/OECDCreditorReportingSystem",
    "recipient": "provenance/OECDDAC2A",
    "donor": "provenance/OECDDAC1",
}


def _facts(index: int, **fields: object) -> ShapeFacts:
    base = ShapeFacts(
        index=index,
        population_type="FinancialFlow",
        measured_property="amount",
        stat_type="measuredValue",
        qualifier="Nominal",
        netting=None,
        flow_types=None,
        datasets=(),
        available=None,
    )
    return replace(base, **fields)


def _ctx(*, pre_ge: bool = False, case: HouseDefaultCase | None = None) -> Context:
    return Context(pre_ge=pre_ge, dataset_case=case, wanted_dataset=_WANTED[case] if case else None)


_OUTPUT = _facts(0, population_type="EconomicActivity")
_VALUE_ADDED = _facts(1, population_type="EconomicProduction", measured_property="valueAdded")
_GE = _facts(0, measured_property="grantEquivalent")
_AMOUNT = _facts(1, netting=("Gross", "Net"))
_DECLARED_FLOW = _facts(0, datasets=("provenance/Money",), measure=0.8)
_SDG_SERIES = _facts(
    2,
    population_type="undata/sdg/SERIES-DC_FIN_CLIMT",
    measured_property="value",
    qualifier=None,
    measure=0.8,
)
_BY_DATASET = (
    _facts(0, datasets=(_WANTED["sector"],)),
    _facts(1, datasets=(_WANTED["recipient"],)),
    _facts(2, datasets=(_WANTED["donor"],)),
)


@pytest.mark.parametrize(
    ("facts", "context", "chosen", "expected"),
    [
        pytest.param((_OUTPUT, _VALUE_ADDED), _ctx(), 1, 0, id="output-over-value-added"),
        pytest.param(
            (_OUTPUT, replace(_OUTPUT, index=1)), _ctx(), 1, 1, id="nominal-output-only-unchanged"
        ),
        pytest.param(
            (
                _facts(
                    0, population_type="EconomicActivity", stat_type="growthRate", qualifier=None
                ),
                _facts(1, population_type="EconomicActivity", stat_type="growthRate"),
            ),
            _ctx(),
            0,
            0,
            id="output-growth-rates-without-value-added-unchanged",
        ),
        pytest.param((_GE, _AMOUNT), _ctx(pre_ge=True), 0, 1, id="pre-2018-window-amount"),
        pytest.param((_GE, _AMOUNT), _ctx(), 1, 0, id="later-window-grant-equivalent"),
        pytest.param(
            (replace(_GE, population_type="FinancialObligation"), _AMOUNT),
            _ctx(),
            1,
            1,
            id="grant-equivalent-off-financial-flows-unchanged",
        ),
        pytest.param(
            (_facts(0, netting=("Net",)), _facts(1, netting=("Gross", "Net"))),
            _ctx(),
            0,
            1,
            id="gross-capable-over-net-only",
        ),
        pytest.param(_BY_DATASET, _ctx(case="sector"), 2, 0, id="sector-crs"),
        pytest.param(_BY_DATASET, _ctx(case="recipient"), 0, 1, id="recipient-dac2a"),
        pytest.param(_BY_DATASET, _ctx(case="donor"), 0, 2, id="donor-dac1"),
        pytest.param(_BY_DATASET, _ctx(), 2, 2, id="no-place-unchanged"),
        pytest.param(
            (_BY_DATASET[0], _facts(1, datasets=(_WANTED["sector"], _WANTED["recipient"]))),
            _ctx(case="recipient"),
            0,
            1,
            id="a-family-two-datasets-publish-fits-either",
        ),
        pytest.param(
            (
                _facts(0, population_type="FinancialObligation", flow_types=("Commitment",)),
                _facts(1, flow_types=("Disbursement",)),
            ),
            _ctx(),
            0,
            1,
            id="disbursement-over-commitment",
        ),
        pytest.param(
            (_facts(0, available=False), _facts(1, available=True)),
            _ctx(case="recipient"),
            0,
            1,
            id="data-at-the-named-places",
        ),
        # commit_vs_disb runs before default_dataset, so a donor's loan disbursements in
        # one dataset win over the commitments the donor default dataset publishes.
        pytest.param(
            (
                _facts(
                    0,
                    population_type="FinancialObligation",
                    flow_types=("Commitment",),
                    datasets=(_WANTED["donor"],),
                ),
                _facts(1, flow_types=("Disbursement",), datasets=(_WANTED["recipient"],)),
            ),
            _ctx(case="donor"),
            0,
            1,
            id="disbursement-before-the-default-dataset-s-commitment",
        ),
        pytest.param(
            (_DECLARED_FLOW, _SDG_SERIES), _ctx(), 2, 0, id="declared-flow-over-un-series"
        ),
        # data_at_places runs first, so a series with data outlives a flow without it.
        pytest.param(
            (replace(_DECLARED_FLOW, available=False), replace(_SDG_SERIES, available=True)),
            _ctx(case="recipient"),
            2,
            2,
            id="un-series-with-data-over-a-flow-without",
        ),
        pytest.param((_GE,), _ctx(pre_ge=True), 0, 0, id="single-candidate"),
        # amount_vs_ge runs first, so grant equivalent wins over a gross amount.
        pytest.param((_GE, _AMOUNT), _ctx(), 0, 0, id="grant-equivalent-before-gross"),
    ],
)
def test_a_rated_pool_elects_the_shape_the_house_policies_prefer(
    facts: tuple[ShapeFacts, ...], context: Context, chosen: int, expected: int
):
    measures = {f.index: f.measure for f in facts if f.measure is not None}
    pool = PolicyPool(measuring=tuple(f.index for f in facts), measures=measures or None)

    assert apply_house_policies(facts, pool, context, chosen=chosen).survivor == expected


@pytest.mark.parametrize(
    "available", [(None, None), (True, True), (False, False)], ids=["unknown", "both", "neither"]
)
def test_equal_availability_leaves_the_tie_to_the_lower_index(
    available: tuple[bool | None, bool | None],
):
    facts = tuple(_facts(i, available=a) for i, a in enumerate(available))
    pool = PolicyPool(measuring=(1, 0), election={0: 0.4, 1: 0.4})

    choice = apply_house_policies(facts, pool, _ctx(case="recipient"), chosen=1)

    assert (choice.survivor, choice.fired) == (0, ())


def test_the_choice_names_the_policies_that_fired_and_the_pool_in_the_binders_order():
    pool = PolicyPool(measuring=(2, 1, 0))

    choice = apply_house_policies(_BY_DATASET, pool, _ctx(case="sector"), chosen=2)

    assert choice.survivor == 0
    assert choice.fired == ("default_dataset",)
    assert choice.dropped == frozenset({1, 2})
    assert [f.index for f in choice.facts] == [2, 1, 0]


@pytest.mark.parametrize(
    ("holds", "survivor", "dropped"),
    [
        pytest.param(None, 1, {0, 2}, id="no-report-every-shape-holds"),
        pytest.param({0: True, 1: False, 2: True}, 0, {1}, id="the-default-lacks-a-constraint"),
        pytest.param({0: True, 2: True}, 0, {1}, id="a-shape-left-out-does-not-hold"),
        pytest.param({0: False, 1: False, 2: False}, 0, {1, 2}, id="the-pick-holds-its-own"),
    ],
)
def test_the_policies_choose_only_among_the_shapes_that_hold_the_picks_constraints(
    holds: Mapping[int, bool] | None, survivor: int, dropped: set[int]
):
    """A recipient question prefers DAC2a, but a DAC2a shape that does not hold a value the
    binder recognised on its CRS pick is set aside before the dataset policy runs."""
    pool = PolicyPool(measuring=(0, 1, 2))

    choice = apply_house_policies(_BY_DATASET, pool, _ctx(case="recipient"), chosen=0, holds=holds)

    assert (choice.survivor, choice.dropped) == (survivor, frozenset(dropped))


@pytest.mark.parametrize(
    ("fits", "expected"),
    [
        pytest.param((), [0, 1, 2], id="none-fit"),
        pytest.param((0, 1, 2), [0, 1, 2], id="all-fit"),
        pytest.param((1,), [1], id="some-fit"),
    ],
)
def test_a_policy_narrows_only_when_some_not_all_candidates_fit(
    fits: tuple[int, ...], expected: list[int]
):
    facts = [_facts(i, available=i in fits) for i in range(3)]

    kept = apply_policy("data_at_places", facts, _ctx())

    assert [f.index for f in kept] == expected


def test_a_money_shape_beside_a_un_series_does_not_raise_the_bar_for_a_named_value():
    """The binder asks `chooses_on` of facts without measure scores, so the pair's measured
    property stays open to a value the phrase names."""
    facts = tuple(replace(f, measure=None) for f in (_DECLARED_FLOW, _SDG_SERIES))

    assert not chooses_on(facts, _ctx(), "measuredProperty")


def test_a_set_aside_series_leaves_only_shapes_that_measure_the_phrase_as_well():
    general_aid = replace(_DECLARED_FLOW, index=1, measure=0.4)
    facts = (_DECLARED_FLOW, general_aid, _SDG_SERIES)
    pool = PolicyPool(
        measuring=(2, 0, 1),
        election={0: 0.2, 1: 0.3, 2: 0.5},
        measures={f.index: f.measure for f in facts},
    )

    assert apply_house_policies(facts, pool, _ctx(), chosen=2).survivor == 0


def test_the_context_says_when_the_part_states_a_form():
    form = Stated[tuple[str, ...]](value=("share",), stated_by="reader")
    frame = _frame().model_copy(update={"normalisation": FrameNormalisation(form=form)})

    contexts = [
        context_of(
            f, [], [0], wanted_datasets=_WANTED, case_systems=_CASE_SYSTEMS, pool_datasets=()
        )
        for f in (frame, _frame())
    ]

    assert [c.states_form for c in contexts] == [True, False]


def _survivors_of_two() -> tuple[ShapeFacts, ...]:
    """Shapes 0 and 2 have data at the named places; shape 1 does not."""
    return tuple(_facts(i, available=i != 1) for i in range(3))


@pytest.mark.parametrize(
    ("election", "chosen", "expected"),
    [
        pytest.param({0: 0.2, 1: 0.5, 2: 0.3}, 1, 2, id="most-probable-survivor"),
        pytest.param({0: 0.3, 1: 0.1, 2: 0.6}, 0, 2, id="probability-over-the-pick"),
        pytest.param({0: 0.3, 1: 0.4, 2: 0.3}, 2, 0, id="equal-goes-to-lower-index"),
    ],
)
def test_the_election_probability_breaks_the_tie(
    election: dict[int, float], chosen: int, expected: int
):
    pool = PolicyPool(measuring=(0, 1, 2), election=election)

    choice = apply_house_policies(_survivors_of_two(), pool, _ctx(), chosen=chosen)

    assert choice.survivor == expected


def test_a_survivor_with_no_probability_or_rating_reads_as_zero():
    unrated_survivor = PolicyPool(measuring=(0, 1, 2), election={0: 0.0, 1: 0.9})
    assert (
        apply_house_policies(_survivors_of_two(), unrated_survivor, _ctx(), chosen=1).survivor == 0
    )

    pool = PolicyPool(measuring=(0, 1, 2))
    choice = apply_house_policies(
        _survivors_of_two(), pool, _ctx(), chosen=1, ratings={1: 1.0, 2: 0.1}
    )
    assert choice.survivor == 2


@pytest.mark.parametrize(
    ("ratings", "chosen", "expected"),
    [
        pytest.param({0: 0.9, 1: 1.0, 2: 0.6}, 2, 2, id="surviving-pick-over-higher-rating"),
        pytest.param({0: 0.6, 1: 1.0, 2: 0.9}, 1, 2, id="highest-rated-survivor"),
        pytest.param({0: 0.8, 1: 1.0, 2: 0.8}, 1, 0, id="equal-rating-goes-to-lower-index"),
    ],
)
def test_a_rated_pool_without_probabilities_breaks_the_tie_by_rating(
    ratings: dict[int, float], chosen: int, expected: int
):
    pool = PolicyPool(measuring=(2, 1, 0))

    choice = apply_house_policies(_survivors_of_two(), pool, _ctx(), chosen=chosen, ratings=ratings)

    assert choice.survivor == expected


def test_a_pick_outside_the_pool_is_refused():
    with pytest.raises(ValueError, match="not in the pool"):
        apply_house_policies((_GE, _AMOUNT), PolicyPool(measuring=(0, 1)), _ctx(), chosen=2)


def test_shape_facts_read_the_reading_slots_dataset_and_availability():
    netting = SlotKeyDraft(axis="how", property_dcid="nettingBasis", label="netting basis")
    flow = SlotKeyDraft(axis="how", property_dcid="financialFlowType", label="flow type")
    flow_shape = ShapeDraft(
        shape_id="flow",
        label="flow",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=(netting, flow),
        slot_taxonomy={
            "how:nettingBasis": ["Gross", "Net"],
            "how:financialFlowType": ["Disbursement"],
        },
        datasets=("provenance/First", "provenance/Second"),
    )
    plain = replace(
        flow_shape,
        shape_id="plain",
        pop_type_dcid="Person",
        meas_prop_dcid="count",
        meas_qual_dcid=None,
        slot_keys=(),
        slot_taxonomy=None,
        datasets=None,
    )

    facts = shape_facts([plain, flow_shape], [True, False], [1, 0], code_index=get_index())

    assert facts == (
        ShapeFacts(
            index=1,
            population_type="FinancialFlow",
            measured_property="amount",
            stat_type="measuredValue",
            qualifier="Nominal",
            netting=("Gross", "Net"),
            flow_types=("Disbursement",),
            datasets=("provenance/First", "provenance/Second"),
            available=False,
        ),
        ShapeFacts(
            index=0,
            population_type="Person",
            measured_property="count",
            stat_type="measuredValue",
            qualifier=None,
            netting=None,
            flow_types=None,
            datasets=(),
            available=True,
        ),
    )
    assert shape_facts([plain], [], [0], code_index=get_index())[0].available is None


def _packaged_flow(measured_property: str, *slot_properties: str) -> ShapeDraft:
    """A FinancialFlow shape with no recalled members and no stamped datasets, so its slot
    properties select its family in the fixture index."""
    return ShapeDraft(
        shape_id=measured_property,
        label=measured_property,
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid=measured_property,
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=tuple(
            SlotKeyDraft(axis="how", property_dcid=prop, label=prop) for prop in slot_properties
        ),
    )


_IMPUTED = _packaged_flow(
    "attributedAmount",
    "crsPurpose",
    "crsTypeOfFlow",
    "dac2aAidType",
    "financialFlowType",
    "nettingBasis",
)
_CRS_AMOUNT = _packaged_flow(
    "amount", "crsPurpose", "crsTypeOfFlow", "financialFlowType", "nettingBasis"
)


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        pytest.param(
            _IMPUTED,
            ("provenance/ONEImputedMultilateralSectors",),
            id="crs-keyed-imputed-is-its-own-dataset",
        ),
        pytest.param(
            _packaged_flow("attributedAmount", "dac2aAidType", "financialFlowType", "nettingBasis"),
            ("provenance/OECDDAC2A",),
            id="dac2a-keyed-attributed-amount",
        ),
        pytest.param(_CRS_AMOUNT, ("provenance/OECDCreditorReportingSystem",), id="crs-amount"),
    ],
)
def test_shape_facts_read_the_datasets_of_the_packaged_family(
    shape: ShapeDraft, expected: tuple[str, ...]
):
    (facts,) = shape_facts([shape], [], [0], code_index=get_index())

    assert facts.datasets == expected


def test_a_sector_question_prefers_crs_over_the_imputed_attribution():
    """An opt-in table is its own dataset, so the imputed attribution fits no house default."""
    index = get_index()
    facts = shape_facts([_IMPUTED, _CRS_AMOUNT], [], [0, 1], code_index=index)
    context = Context(
        pre_ge=False, dataset_case="sector", wanted_dataset=index.house_defaults()["sector"]
    )

    assert [f.index for f in apply_policy("default_dataset", facts, context)] == [1]


def _frame(
    *,
    window: TimeWindow | None = None,
    latest: bool = False,
    places: Mapping[str, tuple[str, ...]] | None = None,
    open_axes: frozenset[RoleAxis] = frozenset(),
    operations: tuple[Operation, ...] = (),
) -> Frame:
    places = places or {}
    date_request = DateRequest(window=window, latest=latest) if window or latest else None
    return door_frame(
        door="parsed",
        variable="aid",
        entities=list(places),
        entity_roles={
            name: [DoorRole(axis=axis, span=name) for axis in axes] for name, axes in places.items()
        },
        member_entities=frozenset(),
        pins={},
        date_request=date_request,
        unit_text=None,
        scope=None,
        operations=operations,
        open_axes=open_axes,
    )


def _purpose(code_system: str) -> QualifierMatch:
    return QualifierMatch(
        code_system=code_system,
        code_dcid="Code1",
        label="education",
        source="label",
        matched_text="education",
    )


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        pytest.param(
            _frame(window=TimeWindow(start_year=2015, end_year=2017)), True, id="2015-2017"
        ),
        pytest.param(
            _frame(window=TimeWindow(start_year=2016, end_year=2019)), True, id="2016-2019"
        ),
        pytest.param(
            _frame(window=TimeWindow(start_year=2010, end_year=2022)), True, id="2010-2022"
        ),
        pytest.param(
            _frame(window=TimeWindow(start_year=2018, end_year=2022)), False, id="2018-2022"
        ),
        pytest.param(_frame(window=TimeWindow(start_year=2010)), True, id="open-end"),
        pytest.param(_frame(window=TimeWindow(start_year=2019)), False, id="open-end-from-2019"),
        pytest.param(_frame(window=TimeWindow(end_year=2017)), True, id="open-start-to-2017"),
        pytest.param(_frame(window=TimeWindow(end_year=2022)), True, id="open-start-to-2022"),
        pytest.param(_frame(window=TimeWindow(start_year=2022, end_year=2022)), False, id="2022"),
        pytest.param(_frame(latest=True), False, id="latest"),
        pytest.param(_frame(), True, id="no-window"),
    ],
)
def test_the_window_is_pre_grant_equivalent_when_it_starts_before_2018(
    frame: Frame, expected: bool
):
    assert (
        context_of(
            frame, [], [0], wanted_datasets=_WANTED, case_systems=_CASE_SYSTEMS, pool_datasets=()
        ).pre_ge
        is expected
    )


@pytest.mark.parametrize(
    ("places", "qualifiers", "expected", "wanted"),
    [
        pytest.param(
            {"Kenya": ()},
            [[], [_purpose("purposeCode")]],
            "sector",
            _CONVENTION_DATASETS["sector"],
            id="sector-named",
        ),
        pytest.param(
            {"Kenya": ()},
            [[], [_purpose("flowCode")]],
            "recipient",
            _WANTED["recipient"],
            id="undirected",
        ),
        pytest.param({"Germany": ()}, [], "recipient", _WANTED["recipient"], id="undirected-donor"),
        pytest.param(
            {"Kenya": ("destination",)},
            [],
            "recipient",
            _CONVENTION_DATASETS["recipient"],
            id="recipient",
        ),
        pytest.param(
            {"Kenya": ("origin", "destination")},
            [],
            "recipient",
            _CONVENTION_DATASETS["recipient"],
            id="both-axes",
        ),
        pytest.param(
            {"Japan": ("origin",), "Kenya": ()},
            [],
            "recipient",
            _WANTED["recipient"],
            id="donor-and-place",
        ),
        pytest.param(
            {"Japan": ("origin",)}, [], "donor", _CONVENTION_DATASETS["donor"], id="donor-only"
        ),
        pytest.param({}, [], None, _CONVENTION_DATASETS["donor"], id="no-place"),
    ],
)
def test_the_part_names_the_kind_of_question_its_default_dataset_answers(
    places: Mapping[str, tuple[str, ...]],
    qualifiers: list[list[QualifierMatch]],
    expected: HouseDefaultCase | None,
    wanted: str | None,
):
    """A part's convention dataset is the one its basis convention reads. A place named
    without a direction gives a part outside a sector no convention until the direction
    settles, so the kind's house default stands. One that names no place and no line of the total
    reads the providers' dataset."""
    context = context_of(
        _frame(places=places),
        qualifiers,
        [0, 1],
        wanted_datasets=_WANTED,
        case_systems=_CASE_SYSTEMS,
        pool_datasets=tuple(_CONVENTION_DATASETS.values()),
    )

    assert context.dataset_case == expected
    assert context.wanted_dataset == wanted
    assert (context.basis is not None) == (wanted in _CONVENTION_DATASETS.values())


_TOP_RECIPIENTS = Operation(verb="rank", phrase="top recipients", over="destination")


@pytest.mark.parametrize(
    ("open_axes", "operations", "breakdown_systems", "expected"),
    [
        pytest.param(frozenset(), (), (), "donor", id="donor-only"),
        pytest.param(frozenset({"destination"}), (), (), "recipient", id="every-recipient"),
        pytest.param(frozenset(), (_TOP_RECIPIENTS,), (), "recipient", id="top-recipients"),
        pytest.param(frozenset({"destination"}), (), ("purposeCode",), "sector", id="by-sector"),
    ],
)
def test_an_open_axis_and_a_breakdown_name_the_kind_of_question(
    open_axes: frozenset[RoleAxis],
    operations: tuple[Operation, ...],
    breakdown_systems: tuple[str, ...],
    expected: HouseDefaultCase,
):
    """ "Top recipients of US aid" names only a donor and asks every recipient or ranks
    them, so it is a recipient question as "US aid to Kenya" is, and is counted on the
    recipient's basis convention. A breakdown by a sector system makes it a sector
    question as a sector code does."""
    context = context_of(
        _frame(places={"United States": ("origin",)}, open_axes=open_axes, operations=operations),
        [],
        [0, 1],
        wanted_datasets=_WANTED,
        case_systems=_CASE_SYSTEMS,
        pool_datasets=tuple(_CONVENTION_DATASETS.values()),
        breakdown_systems=breakdown_systems,
    )

    assert context.dataset_case == expected
    assert context.wanted_dataset == _CONVENTION_DATASETS[expected]
    assert context.basis is not None
    assert context.basis.convention.dataset == _CONVENTION_DATASETS[expected]


# A recipient's grant equivalents are the CRS's, and its amounts DAC2a's.
_ODA_SHAPES = (
    _facts(0, measured_property="grantEquivalent", datasets=(_CONVENTION_DATASETS["sector"],)),
    _facts(1, netting=("Gross", "Net"), datasets=(_CONVENTION_DATASETS["recipient"],)),
)


# A donor's grant equivalents and amounts, both DAC1's.
_DONOR_SHAPES = tuple(replace(s, datasets=(_CONVENTION_DATASETS["donor"],)) for s in _ODA_SHAPES)


@pytest.mark.parametrize(
    ("places", "shapes", "expected"),
    [
        pytest.param({"Ethiopia": ()}, _ODA_SHAPES, 1, id="in-place-house-default-dataset"),
        pytest.param({"Ethiopia": ("destination",)}, _ODA_SHAPES, 1, id="to-place-recipient-basis"),
        pytest.param({"France": ("origin",)}, _ODA_SHAPES, 0, id="from-place-donor-basis"),
        pytest.param({}, _ODA_SHAPES, 0, id="no-place-window"),
        pytest.param({"Germany": ()}, _DONOR_SHAPES, 0, id="in-place-default-publishes-neither"),
    ],
)
def test_a_place_without_a_direction_leaves_the_measure_to_the_house_default_dataset(
    places: Mapping[str, tuple[str, ...]], shapes: tuple[ShapeFacts, ...], expected: int
):
    """ "ODA in Ethiopia in 2020" names its place without a direction, so the conventions
    elect no basis until the shape settles, and the 2020 window alone would pick grant
    equivalents. `amount_vs_ge` keeps both, and the recipient default (DAC2a) picks the
    amount "ODA to Ethiopia in 2020" is counted on. Where the house default publishes
    neither shape, the window decides."""
    index = get_index()
    context = context_of(
        _frame(window=TimeWindow(start_year=2020, end_year=2020), places=places),
        [],
        [0, 1],
        wanted_datasets=index.house_defaults(),
        case_systems=index.house_case_systems(),
        pool_datasets=tuple(_CONVENTION_DATASETS.values()),
    )
    pool = PolicyPool(measuring=(0, 1))

    assert apply_house_policies(shapes, pool, context, chosen=1).survivor == expected


# Every ODA shape a bare "ODA" recalls: the recipient's and the donor's.
_ALL_ODA_SHAPES = (*_ODA_SHAPES, *(replace(s, index=s.index + 2) for s in _DONOR_SHAPES))


@pytest.mark.parametrize(
    ("place", "axis", "year", "expected"),
    [
        pytest.param("Ethiopia", "destination", 2020, 1, id="recipient-ethiopia"),
        pytest.param("Kenya", "destination", 2015, 1, id="recipient-kenya-pre-ge"),
        pytest.param("Germany", "origin", 2023, 2, id="donor-germany"),
    ],
)
def test_a_place_without_a_direction_read_on_an_axis_is_its_directed_twin(
    place: str, axis: RoleAxis, year: int, expected: int
):
    """A place named without a direction whose axis a rule settles
    (`undirected.settle_undirected_axis`) is the question its directed twin asks, with the same
    kind, basis and wanted dataset, and the same elected shape. "ODA in Ethiopia in 2020" is
    DAC2a's net receipts, and "ODA in Germany in 2023" DAC1's grant equivalents."""
    index = get_index()
    window = TimeWindow(start_year=year, end_year=year)

    def choice(places: Mapping[str, tuple[str, ...]], undirected_axis: RoleAxis | None):
        context = context_of(
            _frame(window=window, places=places),
            [],
            [s.index for s in _ALL_ODA_SHAPES],
            wanted_datasets=index.house_defaults(),
            case_systems=index.house_case_systems(),
            pool_datasets=tuple(dict.fromkeys(d for s in _ALL_ODA_SHAPES for d in s.datasets)),
            undirected_axis=undirected_axis,
        )
        pool = PolicyPool(measuring=tuple(s.index for s in _ALL_ODA_SHAPES))
        return context, apply_house_policies(_ALL_ODA_SHAPES, pool, context, chosen=0).survivor

    undirected = choice({place: ()}, axis)
    directed = choice({place: (axis,)}, None)

    assert undirected == directed
    assert undirected[1] == expected


@pytest.mark.parametrize("directions", [["undirected"], ["destination"]])
def test_a_restricted_part_without_a_direction_keeps_the_convention_its_datasets_read(
    directions: list[str],
):
    """A part admitting a restriction code is a restricted part whatever direction its place
    takes, and where its datasets lack the CRS it takes the convention of the first one a
    convention reads, here DAC2a's net receipts."""
    basis = elect_part_basis(
        datasets=["provenance/OECDDAC2A"],
        directions=directions,
        admitted_systems=("crsTypeOfFinance",),
        admitted_codes=(),
        sector_systems=(),
        window=TimeWindow(start_year=2020, end_year=2020),
        entries=(),
    )

    assert basis is not None
    assert (basis.convention.shape, basis.basis) == ("recipient_all_sectors", "net")


_DAC1 = "provenance/OECDDAC1"


@pytest.mark.parametrize(
    ("datasets", "directions", "code", "basis"),
    [
        pytest.param((_DAC1,), (), OECD_HEADLINE.line[1], "net", id="the-plain-total"),
        pytest.param((_DAC1,), (), "DAC1AidType1015", "net", id="bilateral-oda"),
        pytest.param((_DAC1,), (), "DAC1AidType2000", "net", id="multilateral-oda"),
        pytest.param((_DAC1,), (), None, "net", id="no-code"),
        pytest.param((_DAC1,), (), "dac1AidType_another_line", None, id="another-line"),
        pytest.param(
            (_DAC1,), ("origin",), "dac1AidType_another_line", "net", id="a-named-providers-line"
        ),
        pytest.param(("provenance/OECDDAC2A",), (), None, None, id="another-dataset"),
    ],
)
def test_a_part_that_names_no_place_takes_the_providers_convention_for_the_plain_total(
    datasets, directions, code, basis
) -> None:
    election = elect_part_basis(
        datasets=datasets,
        directions=directions,
        admitted_systems=("dac1AidType",) if code else (),
        admitted_codes=(code,) if code else (),
        sector_systems=("crsPurpose",),
        window=TimeWindow(start_year=2015, end_year=2015),
        entries=(),
    )
    assert (None if election is None else election.basis) == basis


@pytest.mark.parametrize(
    ("datasets", "basis"),
    [
        pytest.param(("provenance/OECDDAC2A",), "net", id="a-convention-dataset"),
        pytest.param(
            ("provenance/OECDCreditorReportingSystem",), "gross", id="another-rows-dataset"
        ),
        pytest.param(("provenance/WorldBankWDI",), None, id="no-convention-dataset"),
    ],
)
def test_a_pool_no_convention_dataset_publishes_elects_no_basis(datasets, basis):
    """The policies elect a basis only for a pool a dataset the conventions read publishes,
    as the part's basis record does, so a pool served elsewhere keeps the house default. A
    recipient's pool the CRS alone publishes takes the CRS's own gross convention, since
    the recipient's net convention is DAC2a's."""
    context = context_of(
        _frame(places={"Kenya": ("destination",)}),
        [],
        [0],
        wanted_datasets=_WANTED,
        case_systems=_CASE_SYSTEMS,
        pool_datasets=datasets,
    )

    assert (context.basis.basis if context.basis is not None else None) == basis


def test_a_packaged_purpose_code_makes_a_sector_question():
    index = get_index()
    context = context_of(
        _frame(places={"Kenya": ()}),
        [[_purpose("crsPurpose")]],
        [0],
        wanted_datasets=index.house_defaults(),
        case_systems=index.house_case_systems(),
        pool_datasets=("provenance/OECDCreditorReportingSystem",),
    )

    assert (context.dataset_case, context.wanted_dataset) == (
        "sector",
        "provenance/OECDCreditorReportingSystem",
    )


def test_a_sector_admitted_outside_the_pool_names_no_sector():
    context = context_of(
        _frame(),
        [[], [_purpose("purposeCode")]],
        [0],
        wanted_datasets=_WANTED,
        case_systems=_CASE_SYSTEMS,
        pool_datasets=(),
    )

    assert context.dataset_case is None


_SHAPE_OF_CASE: Mapping[HouseDefaultCase, PartShape] = {
    "sector": "sector_or_restriction",
    "recipient": "recipient_all_sectors",
    "donor": "donor_only",
}


def _audit_cases() -> list[dict]:
    return json.loads(_AUDIT_CASES.read_text())


@pytest.mark.parametrize(
    "case", _audit_cases(), ids=lambda case: f"{case['item']}-{case['policy']}"
)
def test_each_policy_keeps_the_shapes_the_label_audit_kept(case: dict):
    """Policy steps the label audit recorded on dev, corpus, planner and synthetic items, each
    with the facts of the shapes it saw and the shapes it kept, replayed under the measure
    basis the conventions give the item's kind of question and window. A window the audit
    recorded as starting before 2018 is replayed as lying before it, which elects the basis
    a window crossing 2018 does on every shape. `data_at_places` keeps every shape with data
    at the named places, as the engine's policy does."""
    dataset_case = case["context"]["dataset_case"]
    pre_ge = case["context"]["pre_ge"]
    basis = (
        elect_basis(
            shape=_SHAPE_OF_CASE[dataset_case],
            window="before_2018" if pre_ge else "from_2018",
            entries=(),
        )
        if dataset_case
        else None
    )
    context = Context(
        pre_ge=pre_ge,
        dataset_case=dataset_case,
        wanted_dataset=basis.convention.dataset if basis is not None else None,
        basis=basis,
    )
    facts = [
        ShapeFacts(
            **{
                **shape,
                "netting": tuple(shape["netting"]) if shape["netting"] is not None else None,
                "flow_types": (
                    tuple(shape["flow_types"]) if shape["flow_types"] is not None else None
                ),
                "datasets": tuple(shape["datasets"]),
            }
        )
        for shape in case["shapes"]
    ]
    policy: PolicyName = case["policy"]

    kept = apply_policy(policy, facts, context)

    assert [f.index for f in kept] == case["expected"]


@pytest.mark.parametrize(
    ("policy", "facts", "context", "expected"),
    [
        pytest.param(
            "amount_vs_ge",
            (_facts(0, measured_property="attributedAmount"), _AMOUNT, _GE),
            _ctx(pre_ge=True),
            [0, 1],
            id="imputed-flow-beside-amount-and-ge",
        ),
        pytest.param(
            "amount_vs_ge",
            (_GE, _AMOUNT, _SDG_SERIES),
            _ctx(),
            [0, 2],
            id="sdg-series-beside-flows",
        ),
        pytest.param(
            "net_vs_gross",
            (_facts(0), _facts(1, netting=("Net",)), _facts(2, netting=("Gross", "Net"))),
            _ctx(),
            [0, 2],
            id="no-netting-slot",
        ),
        pytest.param(
            "commit_vs_disb",
            (
                _facts(0, population_type="FinancialObligation"),
                _facts(1, flow_types=("Disbursement",)),
                _SDG_SERIES,
            ),
            _ctx(),
            [1, 2],
            id="sdg-series-beside-commitment",
        ),
        pytest.param(
            "nominal_vs_va",
            (_OUTPUT, _VALUE_ADDED, _SDG_SERIES),
            _ctx(),
            [0, 2],
            id="sdg-series-beside-output",
        ),
        pytest.param(
            "declared_basis",
            (
                _facts(0, measured_property="attributedAmount", datasets=(_WANTED["sector"],)),
                _facts(1, datasets=(_WANTED["donor"],)),
            ),
            _ctx(),
            [0, 1],
            id="attributed-amounts-beside-another-dataset-s-amounts",
        ),
        pytest.param(
            "declared_basis",
            (
                _facts(0, measured_property="attributedAmount"),
                _facts(1, measured_property="grantEquivalent"),
                _facts(2),
            ),
            _ctx(),
            [1, 2],
            id="grant-equivalent-beside-amounts-left-to-amount-vs-ge",
        ),
        pytest.param(
            "money_over_un_series",
            (
                replace(_DECLARED_FLOW, population_type="FinancialObligation"),
                _SDG_SERIES,
            ),
            _ctx(),
            [0],
            id="declared-obligation-over-un-series",
        ),
        pytest.param(
            "money_over_un_series",
            (replace(_DECLARED_FLOW, population_type="Person"), _SDG_SERIES),
            _ctx(),
            [0, 2],
            id="un-series-beside-a-count",
        ),
        pytest.param(
            "money_over_un_series",
            (replace(_SDG_SERIES, index=0), _SDG_SERIES),
            _ctx(),
            [0, 2],
            id="un-series-alone",
        ),
        pytest.param(
            "money_over_un_series",
            (replace(_DECLARED_FLOW, measure=0.69), _SDG_SERIES),
            _ctx(),
            [0, 2],
            id="un-series-measuring-better",
        ),
        pytest.param(
            "money_over_un_series",
            (replace(_DECLARED_FLOW, measure=0.75), _SDG_SERIES),
            _ctx(),
            [0],
            id="money-short-by-exactly-the-margin",
        ),
        pytest.param(
            "money_over_un_series",
            (replace(_DECLARED_FLOW, measure=None), replace(_SDG_SERIES, measure=None)),
            _ctx(),
            [0, 2],
            id="no-measure-scores",
        ),
        pytest.param(
            "money_over_un_series",
            (replace(_DECLARED_FLOW, available=False), _SDG_SERIES),
            _ctx(),
            [0, 2],
            id="money-without-data-beside-a-series-of-unknown-data",
        ),
        pytest.param(
            "money_over_un_series",
            (_DECLARED_FLOW, _SDG_SERIES),
            replace(_ctx(), states_form=True),
            [0, 2],
            id="a-stated-form",
        ),
    ],
)
def test_a_policy_keeps_every_shape_outside_the_pair_it_compares(
    policy: PolicyName, facts: tuple[ShapeFacts, ...], context: Context, expected: list[int]
):
    """A policy judges only the shapes its convention compares and keeps every other one,
    so `amount_vs_ge` keeps an imputed multilateral flow beside the amount it prefers to
    grant equivalent."""
    kept = apply_policy(policy, facts, context)

    assert [f.index for f in kept] == expected
