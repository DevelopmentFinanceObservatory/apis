"""The other values a counted resubmit lists for its bound slots where the graph walk decides
the family (`bound_options.read_bound_options`), and the rows it counts for each.

Each family is synthetic: a handful of variables of one five-tuple, each with its constraint
values, declared roles and years. Counts are the rows a resubmit of the pick serves.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft, identity_shape_for
from dfo_apis.search.families.values.measure_election import OptionServedFact, SeriesRows
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.retrieval.plans.plan_kinds import PairPlan
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, RoleNames
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from search.engine.region.option_coverage import RoleServedFilter, option_axis_facts
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.resubmit_request import ResubmitIdentityPayload
from search.engine.region.result import RegionResult
from search.engine.region.state import EngineOptions
from search.engine.response_cache_keys import _is_unstorable_warning
from search.engine.same_shape import _union_option_axis_facts
from tests.apis.search.support._axis_doubles import AxisConfirmingGraphReader
from tests.apis.search.support._base_identity import (
    destination_entity,
    make_base,
    subject_entity,
)
from tests.apis.search.support._builders import unbound_slot, value_slot
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import materialise_double_from_obs
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_counting_bound_options",
)


@pytest.fixture
def _counting_bound_options() -> Iterator[None]:
    """Run each test as routes 4 and 7 of `/v2` run their answers, counting bound options."""
    with answering(AnswerProfile(counts_bound_options=True)):
        yield


_KEN = "country/KEN"
_USA = "country/USA"
_PROVIDER = "financingProvider"
_RECIPIENT = "financingRecipient"


@dataclass(frozen=True)
class Var:
    """One variable: its constraint values, its declared roles, and its years with data."""

    constraints: Mapping[str, str]
    years: int
    roles: tuple[str, ...] = ()


@dataclass
class _Reader(AxisConfirmingGraphReader):
    """Records each read of a family sample, fails it when `lost`, and drops each arc of
    `dropped` from a read of several variables, as a batch read can. The mint's walk of an
    option in `failing` fails, and one in `stalled` waits out the bound on its reads."""

    lost: bool = False
    failing: frozenset[str] = frozenset()
    stalled: frozenset[str] = frozenset()
    dropped: frozenset[tuple[str, str]] = frozenset()
    samples: list[dict[str, str]] = field(default_factory=list)

    def __getattr__(self, method: str) -> Any:
        """The observation reads of `inner`, which this reader does not answer itself."""
        if method == "inner":
            raise AttributeError(method)
        return getattr(self.inner, method)

    def node_subjects(self, dcid, *, property, filters=None, max_results, deadline=None):
        if max_results == settings().resubmit_axis_sample:
            self.samples.append(dict(filters or {}))
            if self.lost:
                raise GraphInfraError("family sample")
        elif self.failing.intersection((filters or {}).values()):
            raise GraphInfraError("option walk")
        elif self.stalled.intersection((filters or {}).values()):
            bound = bounded_deadline(deadline)
            assert bound is not None
            while (left := bound - time.monotonic()) > 0:
                time.sleep(left)
            raise TimeoutError("option walk")
        return super().node_subjects(
            dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
        )

    def node_arcs_many(self, dcids, *, properties, individual_probe_budget=None, deadline=None):
        read = super().node_arcs_many(dcids, properties=properties)
        if len(dcids) > 1:
            for dcid, prop in self.dropped:
                if read.get(dcid) and prop in properties:
                    read[dcid] = {**read[dcid], prop: ()}
        return read


def _nodes(*dcids: str) -> dict:
    return {"nodes": [{"dcid": dcid} for dcid in dcids]}


def _describe(
    family: Mapping[str, Var],
    bound: Mapping[str, str],
    *,
    unbound: Sequence[str] = (),
    per_capita: bool = False,
    option_coverage: bool = True,
    lost: bool = False,
    dropped: frozenset[tuple[str, str]] = frozenset(),
    failing: frozenset[str] = frozenset(),
    stalled: frozenset[str] = frozenset(),
):
    """A resubmit of `bound` to Kenya over `family`: its region, each menu's rows by option
    value, the posted id and the reader. A family whose variables declare roles binds Kenya as
    the recipient, and any other as the place."""
    role_bearing = any(var.roles for var in family.values())
    denominator = {"nodes": [{"dcid": "PerCapita", "types": ["ProvisionalNode"]}]}
    arcs = {
        name: {
            "typeOf": _nodes("StatisticalVariable"),
            "name": {"nodes": [{"value": name}]},
            "populationType": _nodes("TestPopulation"),
            "measuredProperty": _nodes("testAmount"),
            "statType": _nodes("measuredValue"),
            "measurementQualifier": _nodes("Nominal"),
            **({"measurementDenominator": denominator} if per_capita else {}),
            "constraintProperties": _nodes(*var.constraints),
            **({"observationProperties": _nodes(*var.roles)} if var.roles else {}),
            **{prop: _nodes(value) for prop, value in var.constraints.items()},
        }
        for name, var in family.items()
    }
    obs = {
        f"{name}|{_KEN}": [
            {
                "facetId": "f",
                "obsCount": var.years,
                "dates": [str(2000 + year) for year in range(var.years)],
                "values": [1.0] * var.years,
            }
        ]
        for name, var in family.items()
        if not var.roles
    }
    codes = {value for var in family.values() for value in var.constraints.values()}
    graph = FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            _USA: {"label": "United States", "type": "Country"},
            "PerCapita": {
                "label": "PerCapita",
                "type": "ProvisionalNode",
                "arcs": {"typeOf": _nodes("ProvisionalNode")},
            },
            **{code: {"label": code, "type": "Thing"} for code in codes},
            **{
                name: {"label": name, "type": "StatisticalVariable", "arcs": found}
                for name, found in arcs.items()
            },
        },
        obs=obs,
    )
    inner, materialise_sdmx = materialise_double_from_obs(obs)
    reader = _Reader(
        family_arcs=arcs,
        inner=inner,
        graph=graph,
        lost=lost,
        dropped=dropped,
        failing=failing,
        stalled=stalled,
    )
    coverage = build_coverage_index(
        [
            (
                name,
                "f",
                _USA if _PROVIDER in var.roles else ABSENT_ENTITY,
                _KEN,
                [2000 + year for year in range(var.years)],
            )
            for name, var in family.items()
            if var.roles
        ],
        role_names={
            name: RoleNames(
                donor=_PROVIDER if _PROVIDER in var.roles else None, recipient=_RECIPIENT
            )
            for name, var in family.items()
            if var.roles
        },
    )
    spec_id, identity = make_base(
        identity_shape_for(
            pop_type_dcid="TestPopulation",
            meas_prop_dcid="testAmount",
            stat_type_dcid="measuredValue",
            meas_qual_dcid="Nominal",
            meas_denom_dcid=None,
            meas_denom_unresolved=per_capita,
        ),
        [
            *(value_slot("how", prop, prop, value) for prop, value in bound.items()),
            *(unbound_slot("how", prop, prop) for prop in unbound),
        ],
        entities=[destination_entity(_KEN) if role_bearing else subject_entity(_KEN)],
    )
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=ResubmitIdentityPayload(identity=identity),
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=FakeCoverageService(coverage).snapshot(),
        options=EngineOptions(
            materialise_graph=reader,
            materialise_sdmx=materialise_sdmx,
            deadline=time.monotonic() + 60,
            include_option_coverage=option_coverage,
        ),
    )
    assert region.status == "definite", region.no_data_reason
    assert region.specs[0].spec_id == spec_id
    menus = {
        so.key.property.ref: {o.value.ref.ref: o.served_rows for o in so.options}
        for so in region.specs[0].resolved.slot_options
        if so.key.property is not None
    }
    return region, menus, reader


_WOMEN = {"women": Var({"gender": "Female"}, 5)}
_WOMEN_AND_MEN = {**_WOMEN, "men": Var({"gender": "Male"}, 3)}


@pytest.mark.parametrize("per_capita", [False, True], ids=["no-denominator", "provisional"])
def test_a_bound_slot_counts_the_other_values_of_its_family(per_capita: bool):
    """The mint reads a `ProvisionalNode` denominator as unresolved, and so does the sample."""
    region, menus, _reader = _describe(_WOMEN_AND_MEN, {"gender": "Female"}, per_capita=per_capita)

    assert menus == {"gender": {"Female": 5, "Male": 3}}
    assert region.warnings == ()
    assert [sv.ref.ref for sv in region.specs[0].resolved.members] == ["women"]


def test_a_value_no_variable_includes_beside_the_other_bound_slots_is_not_listed():
    """`Other` is a gender no variable gives an age group. Each bound slot takes one read,
    and an undeclared axis one more over the whole family."""
    family = {
        "girls": Var({"gender": "Female", "age": "Infant"}, 5),
        "boys": Var({"gender": "Male", "age": "Infant"}, 4),
        "older_girls": Var({"gender": "Female", "age": "Child"}, 3),
        "others": Var({"gender": "Other"}, 2),
    }
    _region, menus, reader = _describe(
        family, {"gender": "Female", "age": "Infant"}, unbound=["maritalStatus"]
    )

    assert menus == {"gender": {"Female": 5, "Male": 4}, "age": {"Infant": 5, "Child": 3}}
    assert len(reader.samples) == 3


def test_the_sample_takes_the_variables_that_name_the_bound_slot(
    monkeypatch: pytest.MonkeyPatch,
):
    """Four variables of another breakdown sort ahead of the two genders, and the sample
    holds three."""
    monkeypatch.setattr(settings(), "resubmit_axis_sample", 3)
    workers = {f"a{i}": Var({"employment": f"Job{i}"}, 1) for i in range(4)}

    _region, menus, _reader = _describe({**workers, **_WOMEN_AND_MEN}, {"gender": "Female"})

    assert menus == {"gender": {"Female": 5, "Male": 3}}


_TYPED = {
    "a_loans": Var({"instrument": "Loan"}, 5, (_RECIPIENT,)),
    "b_bonds_by_provider": Var({"instrument": "Bond"}, 2, (_PROVIDER, _RECIPIENT)),
    "c_bonds": Var({"instrument": "Bond"}, 4, (_RECIPIENT,)),
}


def test_a_truncated_sample_counts_no_option_over_a_part_of_its_total(
    monkeypatch: pytest.MonkeyPatch,
):
    """The sample holds bonds by provider and not the bond total a pick serves, so the menu
    lists the bound value alone."""
    monkeypatch.setattr(settings(), "resubmit_axis_sample", 2)

    region, menus, reader = _describe(_TYPED, {"instrument": "Loan"})

    assert list(menus["instrument"]) == ["Loan"]
    assert len(reader.samples) == 1
    assert region.warnings == ()


@pytest.mark.parametrize(
    "prop",
    [
        "instrument",
        "constraintProperties",
        "populationType",
        "measuredProperty",
        "statType",
        "measurementQualifier",
    ],
)
def test_an_option_whose_one_variable_loses_an_arc_in_a_batch_read_stays_counted(prop: str):
    """A read of the bond total alone has the arc a read of several variables dropped."""
    family = {name: _TYPED[name] for name in ("a_loans", "c_bonds")}
    _region, menus, _reader = _describe(
        family, {"instrument": "Loan"}, dropped=frozenset({("c_bonds", prop)})
    )

    assert menus == {"instrument": {"Loan": 5, "Bond": 4}}


def test_an_option_the_mint_cannot_settle_stays_listed_beside_the_counted_ones():
    """The two grant variables declare role sets neither of which contains the other, so the
    mint elects neither. Loans and bonds keep their counts."""
    family = {
        **_TYPED,
        "d_grants": Var({"instrument": "Grant"}, 2, (_PROVIDER, _RECIPIENT)),
        "e_grants": Var({"instrument": "Grant"}, 2, ("creditor", _RECIPIENT)),
    }
    _region, menus, _reader = _describe(family, {"instrument": "Loan"})

    assert menus == {"instrument": {"Loan": 5, "Bond": 4, "Grant": None}}


@pytest.mark.parametrize("listed", [False, True], ids=["walked", "listed"])
def test_a_variable_the_mint_cannot_admit_leaves_the_other_options_counted(
    listed: bool, unlisted_index: CodeIndex
):
    """A grant variable names the subject among its observation properties, which the mint
    refuses. It gives the menu no value, and the request still answers."""
    family = {**_TYPED, "d_grants": Var({"instrument": "Grant"}, 2, ("observationAbout",))}
    if listed:
        rows = tuple(
            StatVarRow(
                dcid=name,
                population_type="TestPopulation",
                measured_property="testAmount",
                stat_type="measuredValue",
                measurement_qualifier="Nominal",
                measurement_denominator=None,
                observation_properties=var.roles,
                constraint_properties=dict(var.constraints),
            )
            for name, var in family.items()
        )
        unlisted_index.listed_statvars = rows
        unlisted_index.listed_by_five_tuple = {
            FiveTuple("TestPopulation", "testAmount", "measuredValue", "Nominal"): rows
        }

    region, menus, reader = _describe(family, {"instrument": "Loan"})

    assert menus == {"instrument": {"Loan": 5, "Bond": 4}}
    assert region.warnings == ()
    assert len(reader.samples) == (0 if listed else 1)


@pytest.mark.parametrize("loss", ["failing", "stalled"])
def test_an_option_whose_walk_is_lost_is_uncounted_beside_the_resolved_ones(
    loss: str, monkeypatch: pytest.MonkeyPatch
):
    """One option's read fails, or waits until the budget ends. Loans and bonds keep their
    counts, grants stay listed, and the warning keeps the answer out of every cache."""
    monkeypatch.setattr(settings(), "fail_open_read_budget_s", 1.0)
    family = {**_TYPED, "d_grants": Var({"instrument": "Grant"}, 2, (_RECIPIENT,))}

    region, menus, _reader = _describe(
        family, {"instrument": "Loan"}, **{loss: frozenset({"Grant"})}
    )

    assert menus == {"instrument": {"Loan": 5, "Bond": 4, "Grant": None}}
    [warning] = region.warnings
    assert warning.code == "option_coverage_probe_failed"
    assert _is_unstorable_warning(warning, refused_at_build=frozenset())


def test_an_answer_that_counts_no_options_reads_none_and_warns_of_none():
    region, menus, reader = _describe(
        _WOMEN_AND_MEN, {"gender": "Female"}, option_coverage=False, lost=True
    )

    assert list(menus["gender"]) == ["Female"]
    assert reader.samples == []
    assert region.warnings == ()


def test_a_lost_read_leaves_the_bound_value_under_an_unstorable_warning():
    """With an undeclared axis to confirm, a lost read fails the request."""
    region, menus, _reader = _describe(_WOMEN_AND_MEN, {"gender": "Female"}, lost=True)

    assert menus == {"gender": {"Female": 5}}
    [warning] = region.warnings
    assert warning.code == "option_coverage_probe_failed"
    assert _is_unstorable_warning(warning, refused_at_build=frozenset())

    with pytest.raises(GraphInfraError):
        _describe(_WOMEN_AND_MEN, {"gender": "Female"}, unbound=["maritalStatus"], lost=True)


def _debt_row(flow: str) -> StatVarRow:
    return StatVarRow(
        dcid=flow,
        population_type="FinancialFlow",
        measured_property="amount",
        stat_type="measuredValue",
        measurement_qualifier="Nominal",
        measurement_denominator=None,
        observation_properties=(_RECIPIENT,),
        constraint_properties={"financialFlowType": flow},
    )


def _debt_facts(menu: Sequence[str], years: Mapping[str, list[int]]):
    """The counting facts of a first answer on debt service to Kenya, its flow type bound."""
    shape = ShapeDraft(
        shape_id="debt",
        label="debt",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=(SlotKeyDraft(axis="how", property_dcid="financialFlowType", label="flow"),),
        declared_roles=(_RECIPIENT,),
    )
    bound = SlotBindingDraft(
        axis="how", property_dcid="financialFlowType", kind="value", value_dcids=["Servicing"]
    )
    roles = RoleNames(donor=None, recipient=_RECIPIENT)
    return option_axis_facts(
        shape,
        [bound],
        menus={"financialFlowType": menu},
        plan=cast(PairPlan, object()),
        member_facts={},
        served_members=(),
        served_filter=RoleServedFilter(
            probe_entities={_RECIPIENT: [_KEN]},
            open_axes=frozenset(),
            years=None,
            coverage=build_coverage_index(
                [(flow, "f", ABSENT_ENTITY, _KEN, found) for flow, found in years.items()],
                role_names=dict.fromkeys(years, roles),
            ),
        ),
        facets_pinned=False,
    )


def test_a_first_answer_counts_a_bound_slots_options_from_the_rows_the_index_lists(
    unlisted_index: CodeIndex,
):
    """A debt family's variables are listed in the code index, so a first answer counts a
    bound slot's options without a graph read. An option no listed variable includes serves
    nothing."""
    rows = (_debt_row("Servicing"), _debt_row("Interest"))
    unlisted_index.listed_statvars = rows
    unlisted_index.listed_by_five_tuple = {
        FiveTuple("FinancialFlow", "amount", "measuredValue", "Nominal"): rows
    }

    [fact] = _debt_facts(
        ["Servicing", "Interest", "Principal"],
        {"Servicing": [2019, 2020, 2021], "Interest": [2020, 2021]},
    )

    assert {value: len(found) for value, found in fact.served.items()} == {
        "Servicing": 1,
        "Interest": 1,
        "Principal": 0,
    }
    assert fact.undecided == frozenset()


def test_an_open_slot_counts_a_value_that_only_another_role_class_takes(
    unlisted_index: CodeIndex,
):
    """Kenya's debt total states no provider, and IMF credit, its only loan series, does. An
    answer over the total counts loans from the IMF series, which a pick of loans serves.
    Bonds serve nothing: the one bond series that states the recipient also states a maturity,
    which the answer has no slot for, and the other states no recipient, so its rows are not
    Kenya's."""
    total, imf = "dfo/debt/total", "dfo/debt/imf"
    dated, unplaced = "dfo/debt/dated-bonds", "dfo/debt/unplaced-bonds"
    rows = tuple(
        dataclasses.replace(
            _debt_row("Outstanding"),
            dcid=dcid,
            observation_properties=roles,
            constraint_properties=constraints,
        )
        for dcid, roles, constraints in (
            (total, (_RECIPIENT,), {}),
            (imf, (_PROVIDER, _RECIPIENT), {"financingResource": "Loan"}),
            (dated, (_RECIPIENT,), {"financingResource": "Bond", "maturity": "LongTerm"}),
            (unplaced, (_PROVIDER,), {"financingResource": "Bond"}),
        )
    )
    unlisted_index.listed_statvars = rows
    unlisted_index.listed_by_five_tuple = {
        FiveTuple("FinancialFlow", "amount", "measuredValue", "Nominal"): rows
    }

    [fact] = option_axis_facts(
        ShapeDraft(
            shape_id="debt",
            label="debt",
            pop_type_dcid="FinancialFlow",
            meas_prop_dcid="amount",
            stat_type_dcid="measuredValue",
            meas_qual_dcid="Nominal",
            meas_denom_dcid=None,
            slot_keys=(
                SlotKeyDraft(axis="how", property_dcid="financingResource", label="resource"),
            ),
            declared_roles=(_RECIPIENT,),
            sv_arc_facts={
                total: {
                    "populationType": _nodes("FinancialFlow"),
                    "measuredProperty": _nodes("amount"),
                    "statType": _nodes("measuredValue"),
                    "measurementQualifier": _nodes("Nominal"),
                    "observationProperties": _nodes(_RECIPIENT),
                }
            },
        ),
        [],
        menus={"financingResource": ["Loan", "Bond", "Grant"]},
        plan=cast(PairPlan, object()),
        member_facts={},
        served_members=(total,),
        served_filter=RoleServedFilter(
            probe_entities={_RECIPIENT: [_KEN]},
            open_axes=frozenset(),
            years=None,
            coverage=build_coverage_index(
                [
                    (total, "f", ABSENT_ENTITY, _KEN, [2019, 2020, 2021]),
                    (imf, "f", "InternationalMonetaryFund", _KEN, [2020, 2021]),
                    (dated, "f", ABSENT_ENTITY, _KEN, [2021]),
                    (unplaced, "f", _USA, ABSENT_ENTITY, [2020, 2021]),
                ],
                role_names={
                    total: RoleNames(donor=None, recipient=_RECIPIENT),
                    imf: RoleNames(donor=_PROVIDER, recipient=_RECIPIENT),
                    dated: RoleNames(donor=None, recipient=_RECIPIENT),
                    unplaced: RoleNames(donor=_PROVIDER, recipient=None),
                },
            ),
        ),
        facets_pinned=False,
    )

    assert fact.undecided == frozenset()
    assert {value: fact.rows(value).rows for value in ("Loan", "Bond", "Grant")} == {
        "Loan": 2,
        "Bond": 0,
        "Grant": 0,
    }


def test_a_merged_menu_leaves_an_option_one_member_did_not_count_uncounted():
    """One region counts bonds and the other leaves them undecided, so their union has no
    count. Loans, which both count, keep theirs."""
    series = {("sv", "f"): SeriesRows(rows=2, exact=True)}
    regions = [
        SimpleNamespace(
            option_axis_facts=(
                OptionServedFact(property="instrument", served=served, undecided=undecided),
            )
        )
        for served, undecided in (
            ({"Loan": series, "Bond": series}, frozenset()),
            ({"Loan": series}, frozenset({"Bond"})),
        )
    ]

    [fact] = _union_option_axis_facts(cast(list[RegionResult], regions))

    assert fact.served.keys() == {"Loan"}
    assert fact.undecided == {"Bond"}
