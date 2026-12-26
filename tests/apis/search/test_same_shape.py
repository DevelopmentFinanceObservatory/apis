"""Tests how `collapse_same_shape` merges role populations and StatVar counts.

Each recipient has its own donor population. The merged answer unions known donors and reports
unknown when any member's population is unknown.
"""

from __future__ import annotations

import dataclasses

import pytest

from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.spec.coverage import (
    CoverageBare,
    HeldBack,
    YearsWithData,
)
from dfo_apis.search.models.spec.options import (
    EntityOptions,
    SlotOption,
)
from dfo_apis.search.models.spec.resolved_facts import (
    ResolvedFacet,
    RoleAxisFact,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
    EntityGroup,
    EntityRoleDirectional,
)
from dfo_apis.search.models.terms.grammar import (
    BindingUnbound,
    BindingValue,
    GraphRef,
    HeldKind,
    Shape,
    Slot,
    SlotKey,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.models.terms.statvar import (
    StatVar,
)
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.retrieval.plans.plan_kinds import PairPlan
from dfo_apis.search.retrieval.plans.plan_series import PlanSeries
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)
from search.engine.region.result import RegionResult
from search.engine.region.scope import build_scope
from search.engine.same_shape import collapse_same_shape
from search.engine.spec_build import NamedGroup, RoleAxisFactInput, build_spec
from tests.apis.search.support._conjoin_fixtures import region_result
from tests.apis.search.test_conjoin_measure_merge import RECIPIENT_PROP, gr, recipient_only_shape

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _entity_options(role: RoleAxis, dcids: frozenset[str] | None) -> list[EntityOptions]:
    """Mirrors region/option_coverage.py's _entity_options_from_facts for a
    single role axis, at test-fixture scale: real dcid-as-label options when
    the population is known, the explicit-unknown placeholder otherwise."""
    if dcids is None:
        return [
            EntityOptions(entity_ref=None, role=role, options=[], truncated=True, source="observed")
        ]
    options = [
        SlotOption(value=SlotValue(ref=GraphRef(ref=dcid, label=dcid), value_kind="entity"))
        for dcid in sorted(dcids)
    ]
    return [
        EntityOptions(
            entity_ref=None, role=role, options=options, truncated=False, source="observed"
        )
    ]


def role_bound_region(
    recipient_dcid: str,
    *,
    origin_dcids: frozenset[str] | None,
    earliest_index: int,
    options_listed: bool = True,
) -> RegionResult:
    """One recipient's answer with its own donor population. Without ``options_listed``
    the Spec withholds its donor options, as an answer read without option coverage
    does, and only the region's role facts hold the population."""
    shape = recipient_only_shape()
    where_slot = Slot(
        key=SlotKey(axis="where", property=gr(RECIPIENT_PROP), label="recipient"),
        binding=BindingValue(value=SlotValue(ref=gr(recipient_dcid), value_kind="entity")),
    )
    entity = Entity(
        ref=gr(recipient_dcid),
        role=EntityRoleDirectional(role=gr(RECIPIENT_PROP), axis="destination"),
    )
    facts = (RoleAxisFactInput(role="origin", member_dcids=origin_dcids),)
    spec = build_spec(
        identity_version="spec1",
        composite=None,
        open_roles=(),
        measure_elected_properties=frozenset(),
        shape=shape,
        slots=[where_slot],
        stat_vars=[
            StatVar(
                ref=gr(f"sv_{recipient_dcid}"),
                shape_id=shape.shape_id,
                slot_values=[],
                constraint_properties=[],
            )
        ],
        entities=[entity],
        coverage=CoverageBare(has_data=True),
        role_axis_facts=facts,
        entity_options=_entity_options("origin", origin_dcids if options_listed else None),
    )
    region = region_result(spec, f"aid to {recipient_dcid}", earliest_index=earliest_index)
    return dataclasses.replace(region, role_axis_facts=facts)


@pytest.mark.parametrize("options_listed", [True, False], ids=["listed", "withheld"])
def test_a_merged_answer_unions_each_members_own_known_origin_population(options_listed: bool):
    """Two recipients, each with its own known and partly overlapping donor population:
    the merge counts the deduplicated union, whether or not the members' Specs list their
    donors. Listed donors merge into the union, and withheld ones stay withheld."""
    r_a = role_bound_region(
        "country/KEN",
        origin_dcids=frozenset({"country/FRA", "country/DEU"}),
        earliest_index=0,
        options_listed=options_listed,
    )
    r_b = role_bound_region(
        "country/UGA",
        origin_dcids=frozenset({"country/DEU", "country/JPN"}),
        earliest_index=1,
        options_listed=options_listed,
    )

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == []
    merged = effective[0]

    facts = merged.spec.resolved.role_axis_facts
    assert facts == [
        RoleAxisFact(
            role="origin", member_count=3, members_available=True, holds_multilaterals=False
        )
    ]
    assert merged.role_axis_facts == (
        RoleAxisFactInput(
            role="origin", member_dcids=frozenset({"country/FRA", "country/DEU", "country/JPN"})
        ),
    )

    (options,) = merged.spec.resolved.entity_options
    assert options.role == "origin"
    dcids = {o.value.ref.ref for o in options.options if o.value.ref}
    if options_listed:
        assert (dcids, options.truncated) == ({"country/FRA", "country/DEU", "country/JPN"}, False)
    else:
        assert (dcids, options.truncated) == (set(), True)


def test_a_merged_answer_refuses_to_claim_a_population_when_a_member_is_unknown():
    """One recipient's own donor population is known, the other's could not
    be derived (a member_dcids=None corner on that member's own resolve):
    the merge cannot honestly de-duplicate a union from only one known
    side, so it must publish an explicit unknown on both fields rather
    than silently reporting only the known member's own population."""
    r_a = role_bound_region(
        "country/KEN", origin_dcids=frozenset({"country/FRA"}), earliest_index=0
    )
    r_b = role_bound_region("country/UGA", origin_dcids=None, earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == []
    merged = effective[0]

    facts = merged.spec.resolved.role_axis_facts
    # The fixture's StatVars belong to no dataset the code index lists, so no served dataset
    # publishes a multilateral donor either.
    assert facts == [
        RoleAxisFact(
            role="origin", member_count=None, members_available=False, holds_multilaterals=False
        )
    ]

    entity_opts = merged.spec.resolved.entity_options
    assert len(entity_opts) == 1
    assert entity_opts[0].role == "origin"
    assert entity_opts[0].options == []
    assert entity_opts[0].truncated is True


# ---------------------------------------------------------------------------
# collapse_same_shape: resolved.stat_vars.member_count merge rule (#893)
# ---------------------------------------------------------------------------
#
# A where-axis merge groups specs that differ only on place (e.g. "population
# of Kenya and Uganda"), and the same StatVar is typically confirmed at every
# member's own place -- summing member_count would double-count the
# intersection, so same_shape.py publishes max() instead, always marked
# inexact. A what/how merge groups members that differ from each other on
# the diff key's own bound value, but that is not a disjointness guarantee:
# a StatVar whose own constraints are silent on the diff axis's property
# survives every bound value on that axis (role_resolve.py's
# graph_confirm_resolve keeps a member when `constraints.get(prop_dcid)` is
# None) and can land in more than one member's own .items, so summing would
# double-count it. The merge instead reads all_stat_vars, the ref-deduped
# union of every member's own .items already built above: len(all_stat_vars)
# is the true union size when every member's own .items is its complete
# population (member_count_exact true and truncated false on every member),
# and otherwise the merge publishes max(len(all_stat_vars), the largest
# member count), the tightest lower bound available when some member's own
# .items is itself only a sample. A zero-diff roster merge (two mentions
# that resolve to the same identity, differing only in which unbound slots
# each one's own extraction happened to enumerate) is neither: every merge
# gate already pins one resolved identity across the group, so each
# member's own member_count measures the same population rather than a
# disjoint or overlapping one, and the merge publishes max() of the member
# counts (the tightest available lower bound of that one population), exact
# whenever any member's own count is.


def test_a_merged_answer_keeps_every_members_departure_facts():
    """A fact survives with its warning, so the later member's fact reaches the merge."""
    first = role_bound_region(
        "country/KEN", origin_dcids=frozenset({"country/FRA"}), earliest_index=0
    )
    second = role_bound_region(
        "country/UGA", origin_dcids=frozenset({"country/DEU"}), earliest_index=1
    )
    first_fact = DepartureFact(code="direction_discarded", binding_ref="where:", asked="Kenya")
    second_fact = DepartureFact(code="direction_discarded", binding_ref="where:", asked="Uganda")
    first = dataclasses.replace(first, departure_facts={("direction_discarded", "a"): first_fact})
    second = dataclasses.replace(
        second, departure_facts={("direction_discarded", "b"): second_fact}
    )

    (merged,), _ = collapse_same_shape([first, second], identity_version="spec1")

    assert merged.departure_facts == {
        ("direction_discarded", "a"): first_fact,
        ("direction_discarded", "b"): second_fact,
    }


def test_a_merged_answer_records_every_members_question():
    """A merged answer is one part whose `asked` records each member's question: the places
    every member's texts bound and each whole population any member named, with the parties
    every member named for its text, and each note any member states, once. Its unpublished
    wholes are read against the merged Spec, as a rebuilt part reads them, so a fact a
    member held for its own Spec is not the merged answer's. The fixture's StatVars belong
    to no dataset the code index lists, so the merged Spec states none."""
    first = role_bound_region(
        "country/KEN", origin_dcids=frozenset({"country/FRA"}), earliest_index=0
    )
    second = role_bound_region(
        "country/UGA", origin_dcids=frozenset({"country/DEU"}), earliest_index=1
    )
    unpublished = DepartureFact(
        code="whole_total_unpublished", binding_ref="origin:", asked="all donors"
    )
    note = Warning(code="slot_defaulted", severity="warn", message="Counts OOF as well as ODA.")
    first = dataclasses.replace(
        first,
        entity_refs={"Kenya": ("country/KEN",)},
        whole_named={"all donors": ("DACOfficialDonors",)},
        unpublished_whole_facts={first.spec.spec_id: (unpublished,)},
        noted_warnings=(note,),
    )
    second = dataclasses.replace(
        second,
        entity_refs={"Uganda": ("country/UGA",)},
        whole_named={"all donors": ("DACPrivateDonors",)},
        noted_warnings=(note,),
    )

    (merged,), _ = collapse_same_shape([first, second], identity_version="spec1")

    assert merged.entity_refs == {"Kenya": ("country/KEN",), "Uganda": ("country/UGA",)}
    assert merged.whole_named == {"all donors": ("DACOfficialDonors", "DACPrivateDonors")}
    assert merged.unpublished_whole_facts == {}
    assert merged.noted_warnings == (note,)


def where_bound_spec_with_member_count(
    recipient_dcid: str, sv_dcid: str, *, member_count: int, member_count_exact: bool = True
):
    shape = recipient_only_shape()
    where_slot = Slot(
        key=SlotKey(axis="where", property=gr(RECIPIENT_PROP), label="recipient"),
        binding=BindingValue(value=SlotValue(ref=gr(recipient_dcid), value_kind="entity")),
    )
    entity = Entity(
        ref=gr(recipient_dcid),
        role=EntityRoleDirectional(role=gr(RECIPIENT_PROP), axis="destination"),
    )
    return build_spec(
        identity_version="spec1",
        composite=None,
        open_roles=(),
        measure_elected_properties=frozenset(),
        shape=shape,
        slots=[where_slot],
        stat_vars=[
            StatVar(
                ref=gr(sv_dcid), shape_id=shape.shape_id, slot_values=[], constraint_properties=[]
            )
        ],
        entities=[entity],
        coverage=CoverageBare(has_data=True),
        stat_vars_member_count=member_count,
        stat_vars_member_count_exact=member_count_exact,
    )


def test_where_axis_merge_publishes_max_of_member_counts_marked_inexact():
    """Where-axis counts 5 and 7 overlap, so the merged lower bound is 7 and inexact."""
    spec_kenya = where_bound_spec_with_member_count("country/KEN", "sv_kenya", member_count=5)
    spec_uganda = where_bound_spec_with_member_count("country/UGA", "sv_uganda", member_count=7)
    r_a = region_result(spec_kenya, "population of Kenya", earliest_index=0)
    r_b = region_result(spec_uganda, "population of Uganda", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == []
    merged = effective[0].spec.resolved.stat_vars

    assert merged.member_count == 7
    assert merged.member_count_exact is False


def _recipient_and_open_what_shape() -> Shape:
    return Shape(
        shape_id="recipient_and_open_what_test_shape",
        label="Test recipient-plus-open-what shape",
        population_type=gr("FinancialFlow"),
        measured_property=gr("amount"),
        stat_type=gr("measuredValue"),
        measurement_qualifier=None,
        measurement_denominator=None,
        slot_keys=[
            SlotKey(axis="where", property=gr(RECIPIENT_PROP), label="recipient"),
            SlotKey(axis="what", property=gr("prop/B"), label="prop B"),
        ],
        member_count=1,
    )


def roster_variant_spec(
    recipient_dcid: str,
    sv_dcid: str,
    *,
    member_count: int,
    member_count_exact: bool = True,
    carry_open_what_slot: bool,
):
    """Same identity as _where_bound_spec_with_member_count's shape family --
    same recipient, same StatVar -- but built from
    _recipient_and_open_what_shape, whose second slot key ("what"/prop B) is
    never bound. One variant's own resolved.slots roster carries an explicit
    BindingUnbound Slot for that key, the other's roster omits the key
    entirely; _slot_signature reads both as the same ("unbound",) state, so
    the two compare as a zero-differing-key, asymmetric-roster merge rather
    than a real conflict.
    """
    shape = _recipient_and_open_what_shape()
    where_slot = Slot(
        key=SlotKey(axis="where", property=gr(RECIPIENT_PROP), label="recipient"),
        binding=BindingValue(value=SlotValue(ref=gr(recipient_dcid), value_kind="entity")),
    )
    slots = [where_slot]
    if carry_open_what_slot:
        slots.append(
            Slot(
                key=SlotKey(axis="what", property=gr("prop/B"), label="prop B"),
                binding=BindingUnbound(),
            )
        )
    entity = Entity(
        ref=gr(recipient_dcid),
        role=EntityRoleDirectional(role=gr(RECIPIENT_PROP), axis="destination"),
    )
    return build_spec(
        identity_version="spec1",
        composite=None,
        open_roles=(),
        measure_elected_properties=frozenset(),
        shape=shape,
        slots=slots,
        stat_vars=[
            StatVar(
                ref=gr(sv_dcid), shape_id=shape.shape_id, slot_values=[], constraint_properties=[]
            )
        ],
        entities=[entity],
        coverage=CoverageBare(has_data=True),
        stat_vars_member_count=member_count,
        stat_vars_member_count_exact=member_count_exact,
    )


def test_zero_diff_roster_merge_reports_the_shared_population_not_its_double():
    """Two mentions of one identity keep count 5 despite different unbound-slot rosters."""
    spec_a = roster_variant_spec(
        "country/KEN", "sv_kenya", member_count=5, carry_open_what_slot=False
    )
    spec_b = roster_variant_spec(
        "country/KEN", "sv_kenya", member_count=5, carry_open_what_slot=True
    )
    r_a = region_result(spec_a, "population of Kenya", earliest_index=0)
    r_b = region_result(spec_b, "population of Kenya", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == []
    merged = effective[0].spec.resolved.stat_vars

    assert merged.member_count == 5
    assert merged.member_count_exact is True


def test_zero_diff_roster_merge_takes_the_max_and_is_exact_if_any_member_is():
    """The same population has counts 5 and 3; the exact count 5 is the merged result."""
    spec_a = roster_variant_spec(
        "country/KEN",
        "sv_kenya",
        member_count=5,
        member_count_exact=True,
        carry_open_what_slot=False,
    )
    spec_b = roster_variant_spec(
        "country/KEN",
        "sv_kenya",
        member_count=3,
        member_count_exact=False,
        carry_open_what_slot=True,
    )
    r_a = region_result(spec_a, "population of Kenya", earliest_index=0)
    r_b = region_result(spec_b, "population of Kenya", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == []
    merged = effective[0].spec.resolved.stat_vars

    assert merged.member_count == 5
    assert merged.member_count_exact is True


def _what_axis_shape() -> Shape:
    return Shape(
        shape_id="what_axis_member_count_test_shape",
        label="Test what-axis shape",
        population_type=gr("TestPop"),
        measured_property=gr("testMeasure"),
        stat_type=gr("measuredValue"),
        measurement_qualifier=None,
        measurement_denominator=None,
        slot_keys=[SlotKey(axis="what", property=gr("prop/A"), label="prop A")],
        member_count=1,
    )


def _what_bound_spec_with_member_count(
    value_dcid: str, sv_dcid: str, *, member_count: int, member_count_exact: bool = True
):
    shape = _what_axis_shape()
    slot = Slot(
        key=SlotKey(axis="what", property=gr("prop/A"), label="prop A"),
        binding=BindingValue(value=SlotValue(ref=gr(value_dcid), value_kind="enum_value")),
    )
    return build_spec(
        identity_version="spec1",
        composite=None,
        open_roles=(),
        measure_elected_properties=frozenset(),
        shape=shape,
        slots=[slot],
        stat_vars=[
            StatVar(
                ref=gr(sv_dcid), shape_id=shape.shape_id, slot_values=[], constraint_properties=[]
            )
        ],
        entities=[],
        coverage=CoverageBare(has_data=True),
        stat_vars_member_count=member_count,
        stat_vars_member_count_exact=member_count_exact,
    )


def test_what_axis_merge_does_not_double_count_a_shared_stat_var():
    """A shared StatVar counts once across what-axis values."""
    spec_a = _what_bound_spec_with_member_count("male", "sv/shared", member_count=1)
    spec_b = _what_bound_spec_with_member_count("female", "sv/shared", member_count=1)
    r_a = region_result(spec_a, "test a", earliest_index=0)
    r_b = region_result(spec_b, "test b", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == []
    merged = effective[0].spec.resolved.stat_vars

    assert merged.member_count == 1
    assert merged.member_count_exact is True


def test_what_axis_merge_publishes_the_floor_when_both_members_are_exact_but_truncated():
    """Truncated lists cannot prove the union of counts 4 and 6.

    The merged count is 6 and inexact.
    """
    spec_a = _what_bound_spec_with_member_count("c1", "sv/a", member_count=4)
    spec_b = _what_bound_spec_with_member_count("c2", "sv/b", member_count=6)
    r_a = region_result(spec_a, "test a", earliest_index=0)
    r_b = region_result(spec_b, "test b", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == []
    merged = effective[0].spec.resolved.stat_vars
    assert merged.member_count == 6
    assert merged.member_count_exact is False


def test_what_axis_merge_publishes_the_floor_when_a_member_is_truncated_or_inexact():
    """One inexact item list makes the deduplicated union a lower bound."""
    spec_a = _what_bound_spec_with_member_count("c1", "sv/a", member_count=4)
    spec_b = _what_bound_spec_with_member_count(
        "c2", "sv/b", member_count=6, member_count_exact=False
    )
    r_a = region_result(spec_a, "test a", earliest_index=0)
    r_b = region_result(spec_b, "test b", earliest_index=1)

    effective, _residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    merged = effective[0].spec.resolved.stat_vars
    assert merged.member_count == 6
    assert merged.member_count_exact is False


_G7 = NamedGroup(
    label="G7",
    dcid=None,
    member_dcids=frozenset({"country/CAN", "country/FRA"}),
    total="GroupOfSeven",
)


def _g7_region(recipient_dcid: str, *, earliest_index: int) -> RegionResult:
    """Aid from the G7, read as its members, to one recipient."""
    shape = recipient_only_shape()
    where_slot = Slot(
        key=SlotKey(axis="where", property=gr(RECIPIENT_PROP), label="recipient"),
        binding=BindingValue(value=SlotValue(ref=gr(recipient_dcid), value_kind="entity")),
    )
    donor = EntityRoleDirectional(role=gr("financingProvider"), axis="origin")
    entities = [
        Entity(
            ref=gr(recipient_dcid),
            role=EntityRoleDirectional(role=gr(RECIPIENT_PROP), axis="destination"),
        ),
        *(Entity(ref=gr(dcid), role=donor) for dcid in sorted(_G7.member_dcids)),
    ]
    spec = build_spec(
        identity_version="spec1",
        composite=None,
        open_roles=(),
        measure_elected_properties=frozenset(),
        shape=shape,
        slots=[where_slot],
        stat_vars=[
            StatVar(
                ref=gr(f"sv_{recipient_dcid}"),
                shape_id=shape.shape_id,
                slot_values=[],
                constraint_properties=[],
            )
        ],
        entities=entities,
        coverage=CoverageBare(has_data=True),
        named_groups=(_G7,),
    )
    return region_result(
        spec, f"aid from the G7 to {recipient_dcid}", earliest_index=earliest_index
    )


def test_a_merged_answer_keeps_the_total_its_members_reading_leaves_aside():
    """Each member reads the node-less G7 as its members and keeps its total aside
    (`ResolvedSpec.group_totals`). The merged answer, rebuilt from the members' groups,
    keeps it too, so its departure can still name what the members leave out."""
    first = _g7_region("country/KEN", earliest_index=0)
    second = _g7_region("country/UGA", earliest_index=1)
    assert first.spec.resolved.group_totals == {"origin": "GroupOfSeven"}

    (merged,), _ = collapse_same_shape([first, second], identity_version="spec1")

    assert (merged.spec.resolved.entity_groups or {}).get("origin") == EntityGroup(label="G7")
    assert merged.spec.resolved.group_totals == {"origin": "GroupOfSeven"}


_CRS = "dc/base/OECD_CRS"
_IDS = "dc/base/WB_IDS"


def _held(kind: str, source: str, start: int, end: int, *, served: bool) -> HeldBack:
    return HeldBack.model_validate(
        {
            "kind": kind,
            "served": served,
            "source": source,
            "source_name": source.rsplit("/", 1)[-1],
            "start_year": start,
            "end_year": end,
            "reported_share": None,
        }
    )


def _windowed_region(
    recipient_dcid: str,
    *,
    include: list[HeldKind] | None,
    held: list[HeldBack],
    earliest_index: int,
) -> RegionResult:
    """One recipient's answer for 2020 to 2025, opting in to `include`, its coverage
    stating the runs `held`."""
    shape = recipient_only_shape()
    spec = build_spec(
        identity_version="spec1",
        composite=None,
        open_roles=(),
        measure_elected_properties=frozenset(),
        shape=shape,
        slots=[
            Slot(
                key=SlotKey(axis="where", property=gr(RECIPIENT_PROP), label="recipient"),
                binding=BindingValue(value=SlotValue(ref=gr(recipient_dcid), value_kind="entity")),
            )
        ],
        stat_vars=[
            StatVar(
                ref=gr(f"sv_{recipient_dcid}"),
                shape_id=shape.shape_id,
                slot_values=[],
                constraint_properties=[],
            )
        ],
        entities=[
            Entity(
                ref=gr(recipient_dcid),
                role=EntityRoleDirectional(role=gr(RECIPIENT_PROP), axis="destination"),
            )
        ],
        requested_window=TimeWindow(start_year=2020, end_year=2025, include=include),
        coverage=CoverageBare(has_data=True, held_back=held or None),
    )
    return region_result(spec, f"aid to {recipient_dcid}", earliest_index=earliest_index)


_PARTIAL_SERVED = _held("partial", _CRS, 2025, 2025, served=True)
_PROJECTED = _held("projected", _IDS, 2026, 2030, served=False)


@pytest.mark.parametrize(
    ("first", "second", "include", "held"),
    [
        pytest.param(
            (["partial"], [_PARTIAL_SERVED]),
            (["partial"], [_held("partial", _CRS, 2024, 2025, served=True), _PROJECTED]),
            ["partial"],
            [_held("partial", _CRS, 2024, 2025, served=True), _PROJECTED],
            id="union-of-runs",
        ),
        # A member whose read holds no partial year in the window settles no opt-in, as a
        # lagging reporter's does, and still merges with one that settled it.
        pytest.param(
            (["partial"], [_PARTIAL_SERVED]),
            (None, []),
            ["partial"],
            [_PARTIAL_SERVED],
            id="opt-ins-differ",
        ),
        pytest.param(
            (None, []),
            (["partial"], [_PARTIAL_SERVED]),
            ["partial"],
            [_PARTIAL_SERVED],
            id="the-later-member-opts-in",
        ),
    ],
)
def test_a_merged_answer_states_the_union_of_its_members_runs_under_their_opt_in(
    first: tuple[list[HeldKind] | None, list[HeldBack]],
    second: tuple[list[HeldKind] | None, list[HeldBack]],
    include: list[HeldKind],
    held: list[HeldBack],
) -> None:
    """Two recipients' answers over one range merge into one, whatever opt-in each settled
    from its own runs. The merged window opts in to every kind a member's does, and the
    merged answer states the members' runs merged per kind and source, each served as the
    merged window serves it."""
    (merged,), residual = collapse_same_shape(
        [
            _windowed_region("country/KEN", include=first[0], held=first[1], earliest_index=0),
            _windowed_region("country/UGA", include=second[0], held=second[1], earliest_index=1),
        ],
        identity_version="spec1",
    )

    assert residual == []
    window = merged.spec.definition.identity.requested_window
    assert (window.kind, window.include) == ("range", include)
    assert merged.spec.resolved.coverage.held_back == held


def _with_scope(region: RegionResult, *, unsettled: bool) -> RegionResult:
    scope = build_scope("observationAbout", ["country/KEN"], {}, {}, unsettled=unsettled)
    spec = region.spec
    resolved = spec.resolved.model_copy(update={"scope": scope})
    return dataclasses.replace(region, specs=(spec.model_copy(update={"resolved": resolved}),))


@pytest.mark.parametrize("unsettled", [(True, False), (False, True), (False, False)])
def test_a_merged_answer_is_unsettled_when_a_members_place_check_is(
    unsettled: tuple[bool, bool],
) -> None:
    """Members over the same places merge whether or not each settled them."""
    regions = [
        _with_scope(
            _windowed_region(place, include=None, held=[], earliest_index=i), unsettled=fell_back
        )
        for i, (place, fell_back) in enumerate(
            zip(("country/KEN", "country/UGA"), unsettled, strict=True)
        )
    ]

    (merged,), residual = collapse_same_shape(regions, identity_version="spec1")

    assert residual == []
    scope = merged.spec.resolved.scope
    assert scope is not None and scope.unsettled is any(unsettled)


def test_a_merged_answer_with_no_merged_plan_names_the_variables_its_members_serve() -> None:
    """Its `unit_per_series` warning then names every one, with no preview to read them from."""

    def member(dcid: str, index: int) -> RegionResult:
        region = _windowed_region(dcid, include=None, held=[], earliest_index=index)
        (spec,) = region.specs
        per_series = {"unit": ResolvedFacet(selection="per_series", basis="fallback")}
        resolved = spec.resolved.model_copy(update={"facets": per_series})
        facet = Facet(
            obs_count=1,
            earliest_date="2021",
            latest_date="2021",
            facet_id="f",
            provenance_id="p",
        )
        stat_var = f"sv_{dcid}"
        series = PlanSeries(
            stat_var=stat_var,
            role_tuple=((RECIPIENT_PROP, dcid),),
            candidates=(facet,),
            group=(facet,),
        )
        plan = PairPlan(
            share_latest_year=False,
            members=(stat_var,),
            years=None,
            series=(series,),
            declared=NO_DECLARED_POLICIES,
        )
        return dataclasses.replace(
            region,
            specs=(spec.model_copy(update={"resolved": resolved}),),
            served_plans=(plan,),
        )

    with answering(AnswerProfile(unshown_left_out=True)):
        (merged,), _ = collapse_same_shape(
            [member("country/KEN", 0), member("country/UGA", 1)], identity_version="spec1"
        )

    named = merged.spec.resolved.stat_vars.per_series_members
    assert named is not None
    assert [ref.ref for ref in named] == ["sv_country/KEN", "sv_country/UGA"]


def _with_years(region: RegionResult, years: YearsWithData | None) -> RegionResult:
    (spec,) = region.specs
    resolved = spec.resolved.model_copy(update={"years_with_data": years})
    return dataclasses.replace(region, specs=(spec.model_copy(update={"resolved": resolved}),))


@pytest.mark.parametrize(
    ("first", "second", "stated"),
    [
        pytest.param(
            YearsWithData(start_year=2000, end_year=2005, gap_years=[2003]),
            YearsWithData(start_year=2004, end_year=2010, gap_years=[2007]),
            YearsWithData(start_year=2000, end_year=2010, gap_years=[2003, 2007]),
            id="gaps-recomputed-over-the-union",
        ),
        pytest.param(
            YearsWithData(start_year=2000, end_year=2005, gap_years=[2003]),
            YearsWithData(start_year=2002, end_year=2004),
            YearsWithData(start_year=2000, end_year=2005),
            id="a-member-fills-the-others-gap",
        ),
        pytest.param(
            YearsWithData(start_year=2000, end_year=2005, gap_years=[2003]),
            YearsWithData(start_year=2002, end_year=2010, gaps_known=False),
            YearsWithData(start_year=2000, end_year=2010, gaps_known=False),
            id="an-unknown-member-makes-the-union-unknown",
        ),
        pytest.param(
            YearsWithData(start_year=2000, end_year=2005),
            None,
            None,
            id="a-member-states-none",
        ),
    ],
)
def test_a_merged_answer_with_no_merged_plan_states_the_union_of_its_members_years(
    first: YearsWithData, second: YearsWithData | None, stated: YearsWithData | None
) -> None:
    """With no preview reads the merge rebuilds no plan, so it states the years its members
    hold: their union with the gaps recomputed, and none where a member states none."""
    (merged,), residual = collapse_same_shape(
        [
            _with_years(
                _windowed_region("country/KEN", include=None, held=[], earliest_index=0), first
            ),
            _with_years(
                _windowed_region("country/UGA", include=None, held=[], earliest_index=1), second
            ),
        ],
        identity_version="spec1",
    )

    assert residual == []
    assert merged.spec.resolved.years_with_data == stated


@pytest.mark.parametrize(
    ("first", "second", "merged"),
    [
        pytest.param(frozenset({"imputed"}), frozenset({"imputed"}), True, id="same"),
        pytest.param(frozenset({"imputed"}), frozenset(), False, id="one-excludes"),
        pytest.param(frozenset({"imputed"}), frozenset({"dac2a"}), False, id="different"),
    ],
)
def test_parts_excluding_different_sources_keep_their_own_answers(
    first: frozenset[str], second: frozenset[str], merged: bool
):
    """A merged scope reads one set of exclusions (`PartFacts.excluded`), so two recipients
    merge only when their parts exclude the same sources, and the merge keeps them."""
    r_a = role_bound_region("country/KEN", origin_dcids=frozenset(), earliest_index=0)
    r_b = role_bound_region("country/UGA", origin_dcids=frozenset(), earliest_index=1)

    effective, _residual = collapse_same_shape(
        [
            dataclasses.replace(r_a, excluded_sources=first),
            dataclasses.replace(r_b, excluded_sources=second),
        ],
        identity_version="spec1",
    )

    assert len(effective) == (1 if merged else 2)
    assert [region.excluded_sources for region in effective] == (
        [first] if merged else [first, second]
    )
