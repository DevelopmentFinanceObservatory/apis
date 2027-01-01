"""Five-tuple grouping and single-slot merges, including option unions and caps."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.spec.coverage import (
    CoverageBare,
)
from dfo_apis.search.models.spec.options import (
    EntityOptions,
    SlotOption,
    SlotOptions,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
    EntityRoleDirectional,
)
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
    BindingValue,
    Slot,
    SlotKey,
    SlotValue,
)
from dfo_apis.search.models.terms.statvar import (
    StatVar,
)
from search.engine.region.result import RegionResult
from search.engine.same_shape import collapse_same_shape, five_tuple_key
from search.engine.spec_build import build_spec
from tests.apis.search.support._builders import binding_set_slot as _set_slot
from tests.apis.search.support._builders import conjoin_spec as _spec
from tests.apis.search.support._builders import constraint_value_slot as _cv_slot
from tests.apis.search.support._builders import gref as _gr
from tests.apis.search.support._builders import shape_five_tuple as _shape
from tests.apis.search.support._builders import unbound_slot as _unbound_slot
from tests.apis.search.support._conjoin_fixtures import ECON_SHAPE, PERSON_SHAPE, region_result
from tests.apis.search.support._harness import ref_dcid

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _slot_options(prop: str, *dcids: str, truncated: bool = True) -> SlotOptions:
    return SlotOptions(
        key=SlotKey(axis="what", property=_gr(prop), label=prop),
        options=[SlotOption(value=SlotValue(ref=_gr(d), value_kind="enum_value")) for d in dcids],
        truncated=truncated,
        source="observed",
    )


def _spec_with_extra_slots(shape, constraint_val: str, *extra_slots, sv_dcid: str = "test_sv"):
    """For merging unbound-slot rosters (#590)."""
    return build_spec(
        identity_version="spec1",
        composite=None,
        open_roles=(),
        measure_elected_properties=frozenset(),
        shape=shape,
        slots=[_cv_slot("constraintProp", constraint_val), *extra_slots],
        stat_vars=[
            StatVar(
                ref=_gr(sv_dcid), shape_id=shape.shape_id, slot_values=[], constraint_properties=[]
            )
        ],
        entities=[],
        coverage=CoverageBare(has_data=True),
    )


def test_five_tuple_key_basic():
    spec = _spec(PERSON_SHAPE, "any")
    key = five_tuple_key(spec)
    assert key == ("Person", "count", "measuredValue", None, None, False)


def test_five_tuple_key_with_qualifier():
    spec = _spec(ECON_SHAPE, "any")
    key = five_tuple_key(spec)
    assert key == ("EconomicActivity", "amount", "measuredValue", "Nominal", None, False)


def test_five_tuple_key_distinct_shapes():
    spec_person = _spec(PERSON_SHAPE, "any")
    spec_econ = _spec(ECON_SHAPE, "any")
    assert five_tuple_key(spec_person) != five_tuple_key(spec_econ)


def test_five_tuple_key_denominator_unresolved_reads_dcid_and_flag_together():
    """A dangling `ProvisionalNode` target still has a dcid, so the key needs the unresolved flag
    too.
    """
    shape = _shape("EconomicActivity", "amount", denom="PerCapita", denom_unresolved=True)
    spec = _spec(shape, "any")
    assert five_tuple_key(spec) == (
        "EconomicActivity",
        "amount",
        "measuredValue",
        None,
        "PerCapita",
        True,
    )


def test_five_tuple_key_distinguishes_absent_from_unresolved_denominator():
    absent = _spec(_shape("EconomicActivity", "amount"), "any")
    unresolved = _spec(
        _shape("EconomicActivity", "amount", denom="PerCapita", denom_unresolved=True), "any"
    )
    assert five_tuple_key(absent) != five_tuple_key(unresolved)


def test_five_tuple_key_distinguishes_absent_from_dcid_less_unresolved_denominator():
    """A dcid-less dangling target reads the same dcid as an absent arc; only the flag tells them
    apart.
    """
    absent = _spec(_shape("EconomicActivity", "amount"), "any")
    dcid_less_unresolved = _spec(_shape("EconomicActivity", "amount", denom_unresolved=True), "any")
    assert five_tuple_key(absent) != five_tuple_key(dcid_less_unresolved)


def test_five_tuple_key_distinguishes_unresolved_from_resolved_same_dcid():
    resolved = _spec(_shape("EconomicActivity", "amount", denom="PerCapita"), "any")
    unresolved = _spec(
        _shape("EconomicActivity", "amount", denom="PerCapita", denom_unresolved=True), "any"
    )
    assert five_tuple_key(resolved) != five_tuple_key(unresolved)


def test_collapse_same_shape_does_not_merge_across_denominator_resolution_states():
    shape_resolved = _shape("EconomicActivity", "amount", denom="PerCapita")
    shape_unresolved = _shape(
        "EconomicActivity", "amount", denom="PerCapita", denom_unresolved=True
    )
    spec_a = _spec(shape_resolved, "ValA")
    spec_b = _spec(shape_unresolved, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 2
    assert residual == []


def test_collapse_same_shape_single_slot_merges():
    spec_a = _spec(PERSON_SHAPE, "ValA")
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == []
    merged = effective[0]
    assert merged.status == "definite"
    merged_binding = merged.spec.resolved.slots[0].binding
    assert isinstance(merged_binding, BindingSet)
    merged_dcids = {ref_dcid(v.ref) for v in merged_binding.values}
    assert merged_dcids == {"ValA", "ValB"}


def test_collapse_same_shape_unions_slot_options():
    spec_a = _spec(
        PERSON_SHAPE,
        "ValA",
        slot_options=[_slot_options("constraintProp", "ValA")],
    )
    spec_b = _spec(
        PERSON_SHAPE,
        "ValB",
        slot_options=[_slot_options("constraintProp", "ValB")],
    )
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == []
    merged = effective[0]
    merged_binding = merged.spec.resolved.slots[0].binding
    assert isinstance(merged_binding, BindingSet)
    bound_dcids = {ref_dcid(v.ref) for v in merged_binding.values}

    assert len(merged.spec.resolved.slot_options) == 1
    option_dcids = {ref_dcid(o.value.ref) for o in merged.spec.resolved.slot_options[0].options}
    assert bound_dcids <= option_dcids
    assert option_dcids == {"ValA", "ValB"}


def test_collapse_same_shape_preserves_entity_options():
    donor_options = [
        EntityOptions(
            entity_ref="country/JPN",
            role="origin",
            options=[SlotOption(value=SlotValue(ref=_gr("country/JPN"), value_kind="entity"))],
            truncated=False,
            source="seed",
        )
    ]
    spec_a = _spec(
        PERSON_SHAPE,
        "ValA",
        entity_options=donor_options,
    )
    spec_b = _spec(
        PERSON_SHAPE,
        "ValB",
        entity_options=donor_options,
    )
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert effective[0].spec.resolved.entity_options == donor_options


def test_collapse_same_shape_unions_equivalent_readings():
    twin_a = _spec(PERSON_SHAPE, "TwinA", sv_dcid="twin_a_sv")
    twin_b = _spec(PERSON_SHAPE, "TwinB", sv_dcid="twin_b_sv")
    spec_a = _spec(PERSON_SHAPE, "ValA", equivalent_readings=[twin_a])
    spec_b = _spec(PERSON_SHAPE, "ValB", equivalent_readings=[twin_b])
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b], identity_version="spec1")

    merged_twins = effective[0].spec.resolved.equivalent_readings
    assert merged_twins is not None
    assert {t.spec_id for t in merged_twins} == {twin_a.spec_id, twin_b.spec_id}


def test_collapse_same_shape_equivalent_readings_dedupes_by_spec_id():
    twin = _spec(PERSON_SHAPE, "Twin", sv_dcid="twin_sv")
    spec_a = _spec(PERSON_SHAPE, "ValA", equivalent_readings=[twin])
    spec_b = _spec(PERSON_SHAPE, "ValB", equivalent_readings=[twin])
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b], identity_version="spec1")

    merged_twins = effective[0].spec.resolved.equivalent_readings
    assert merged_twins is not None
    assert len(merged_twins) == 1


def test_collapse_same_shape_equivalent_readings_none_when_absent():
    spec_a = _spec(PERSON_SHAPE, "ValA")
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert effective[0].spec.resolved.equivalent_readings is None


def test_collapse_same_shape_slot_options_dedupe_and_truncated_is_disjunctive():
    spec_a = _spec(
        PERSON_SHAPE,
        "ValA",
        slot_options=[_slot_options("constraintProp", "ValA", "Shared", truncated=False)],
    )
    spec_b = _spec(
        PERSON_SHAPE,
        "ValB",
        slot_options=[_slot_options("constraintProp", "Shared", "ValB", truncated=True)],
    )
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b], identity_version="spec1")

    merged_options = effective[0].spec.resolved.slot_options[0]
    option_dcids = [ref_dcid(o.value.ref) for o in merged_options.options]
    assert option_dcids == ["ValA", "Shared", "ValB"]  # first-seen order, no duplicate
    assert merged_options.truncated is True  # branch B was truncated


def test_union_slot_options_recaps_when_merge_exceeds_search_max_options(search_settings):
    search_settings(max_options=3)
    spec_a = _spec(
        PERSON_SHAPE,
        "ValA",
        slot_options=[_slot_options("constraintProp", "OptA", "OptB", truncated=False)],
    )
    spec_b = _spec(
        PERSON_SHAPE,
        "ValB",
        slot_options=[_slot_options("constraintProp", "OptC", "OptD", truncated=False)],
    )
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == []
    merged_options = effective[0].spec.resolved.slot_options[0]
    assert [ref_dcid(o.value.ref) for o in merged_options.options] == ["OptA", "OptB", "OptC"]
    assert merged_options.truncated is True


def test_union_slot_options_under_cap_truncated_is_member_or(search_settings):
    search_settings(max_options=10)
    spec_a = _spec(
        PERSON_SHAPE,
        "ValA",
        slot_options=[_slot_options("constraintProp", "ValA", truncated=False)],
    )
    spec_b = _spec(
        PERSON_SHAPE,
        "ValB",
        slot_options=[_slot_options("constraintProp", "ValB", truncated=True)],
    )
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    merged_options = effective[0].spec.resolved.slot_options[0]
    assert [ref_dcid(o.value.ref) for o in merged_options.options] == ["ValA", "ValB"]
    assert merged_options.truncated is True  # member B's own flag, not the cap


@pytest.mark.parametrize(
    "asked", [("Alpha", "Beta"), ("Beta", "Alpha")], ids=["identity-order", "reversed"]
)
def test_collapse_same_shape_states_its_set_in_identity_order(asked: tuple[str, str]):
    first, second = asked
    r_a = region_result(_spec(PERSON_SHAPE, first), "var A", earliest_index=0)
    r_b = region_result(_spec(PERSON_SHAPE, second), "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b], identity_version="spec1")

    spec = effective[0].spec
    binding = spec.resolved.slots[0].binding
    assert isinstance(binding, BindingSet)
    assert [ref_dcid(v.ref) for v in binding.values] == ["Alpha", "Beta"]
    (identity_slot,) = [s for s in spec.definition.identity.slots if s.binding.state == "set"]
    assert identity_slot.binding.refs == ["Alpha", "Beta"]


_HIV = "CRSPurposeCode13040"
_POPULATION = "CRSPurposeCode130"
_HEALTH = "CRSPurposeCode120"
_EDUCATION = "CRSPurposeCode110"
_WATER = "CRSPurposeCode140"
_HEALTH_GROUP = (_HEALTH, _POPULATION)


def _purpose_region(
    code: str | tuple[str, ...], index: int, *qualifiers: ResolvedQualifier
) -> RegionResult:
    slot = (
        _cv_slot("crsPurpose", code)
        if isinstance(code, str)
        else _set_slot("what", "crsPurpose", "crsPurpose", list(code))
    )
    spec = build_spec(
        identity_version="spec1",
        composite=None,
        open_roles=(),
        measure_elected_properties=frozenset(),
        shape=ECON_SHAPE,
        slots=[slot],
        text_recognized_properties=frozenset({"crsPurpose"}),
        grouped_properties=frozenset() if isinstance(code, str) else frozenset({"crsPurpose"}),
        stat_vars=[
            StatVar(
                ref=_gr("sv"),
                shape_id=ECON_SHAPE.shape_id,
                slot_values=[],
                constraint_properties=[],
            )
        ],
        entities=[],
        coverage=CoverageBare(has_data=True),
        query_qualifiers=list(qualifiers),
    )
    return region_result(spec, f"part {index}", earliest_index=index)


def _record(text: str, code: str, *, union: tuple[str, ...] = ()) -> ResolvedQualifier:
    return ResolvedQualifier(
        text=text,
        named=[_gr(code)],
        slot="crsPurpose",
        disposition="bound",
        operation="union" if union else None,
        selected=[_gr(dcid) for dcid in union],
    )


@pytest.mark.parametrize(
    ("codes", "union", "expected"),
    [
        # 130 has 13040, and the question asks for both.
        ((_POPULATION, _HIV), (_HIV, _POPULATION), None),
        ((_POPULATION, _HIV), (), None),
        ((_HIV, _POPULATION), (), None),
        # Codes that do not nest stay a set whatever union was recorded.
        ((_HEALTH, _HIV), (_HEALTH, _HIV), [_HIV, _HEALTH]),
        ((_HEALTH, _HIV), (), [_HIV, _HEALTH]),
        # A set binds its codes as a value binds its one.
        ((_HEALTH_GROUP, _EDUCATION), (), [_EDUCATION, _HEALTH, _POPULATION]),
        ((_EDUCATION, _HEALTH_GROUP), (), [_EDUCATION, _HEALTH, _POPULATION]),
        (((_EDUCATION, _WATER), _HEALTH_GROUP), (), [_EDUCATION, _HEALTH, _POPULATION, _WATER]),
        ((_HEALTH_GROUP, _HIV), (), None),
        # Parts sharing a code would count it in both.
        (((_HEALTH, _WATER), _HEALTH_GROUP), (), None),
        ((_HEALTH_GROUP, _HEALTH), (), None),
    ],
    ids=[
        "union-selected-both",
        "split-parts",
        "split-parts-narrower-first",
        "no-nesting",
        "no-nesting-split",
        "grouping-and-value",
        "value-and-grouping",
        "grouping-and-grouping",
        "grouping-holds-value",
        "overlapping-groupings",
        "grouping-shares-value",
    ],
)
def test_collapse_same_shape_keeps_a_value_nested_under_another_apart(
    codes: tuple[str | tuple[str, ...], str | tuple[str, ...]],
    union: tuple[str, ...],
    expected: list[str] | None,
):
    first, second = codes
    r_a = _purpose_region(first, 0, _record("first", _first_code(first), union=union))
    r_b = _purpose_region(second, 1, _record("second", _first_code(second)))

    (merged,), residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    if expected is None:
        assert (merged, residual) == (r_a, [("part 1", 1)])
        return
    assert residual == []
    binding = merged.spec.resolved.slots[0].binding
    assert isinstance(binding, BindingSet)
    assert sorted(ref_dcid(v.ref) for v in binding.values) == sorted(expected)
    # A slot filter states one provenance: grouped only when every part grouped.
    (purpose,) = merged.spec.resolved.trace.slot_filters
    both_grouped = not isinstance(first, str) and not isinstance(second, str)
    assert purpose.provenance == ("declared_grouping" if both_grouped else "text_recognized")


def _first_code(code: str | tuple[str, ...]) -> str:
    return code if isinstance(code, str) else code[0]


def test_collapse_same_shape_keeps_every_union_record_of_one_text():
    plain = _record("HIV/AIDS", _HIV)
    joined = _record("HIV/AIDS", _HIV, union=(_HIV, _HEALTH))
    r_a = _purpose_region(_HIV, 0, plain)
    r_b = _purpose_region(_HEALTH, 1, joined, _record("HIV/AIDS", _HIV))

    (merged,), _ = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert merged.spec.resolved.trace.query_qualifiers == [plain, joined]
    assert isinstance(merged.spec.resolved.slots[0].binding, BindingSet)


def test_collapse_same_shape_dedupe_same_value():
    spec_a = _spec(PERSON_SHAPE, "SameVal")
    spec_b = _spec(PERSON_SHAPE, "SameVal")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    # Fewer than 2 distinct refs, so the multislot rule applies.
    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == [("var B", 1)]


def test_collapse_same_shape_folds_absent_vs_unbound_slot_roster():
    """An absent slot key and an explicit `BindingUnbound` both mean no constraint, so the parts
    fold and keep the union roster (#590).
    """
    spec_a = _spec(PERSON_SHAPE, "SameVal")
    spec_b = _spec_with_extra_slots(
        PERSON_SHAPE,
        "SameVal",
        _unbound_slot("what", "incomeStatus", "incomeStatus"),
        _unbound_slot("what", "maritalStatus", "maritalStatus"),
    )
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == []
    merged_slots = effective[0].spec.resolved.slots
    assert all(not isinstance(sl.binding, BindingSet) for sl in merged_slots)
    merged_keys = {(sl.key.axis, sl.key.property.ref) for sl in merged_slots}
    assert ("what", "incomeStatus") in merged_keys
    assert ("what", "maritalStatus") in merged_keys


def test_collapse_same_shape_does_not_fold_unbound_against_a_real_bound_value():
    spec_a = _spec_with_extra_slots(
        PERSON_SHAPE,
        "SameVal",
        _unbound_slot("what", "incomeStatus", "incomeStatus"),
    )
    spec_b = _spec_with_extra_slots(
        PERSON_SHAPE,
        "SameVal",
        _cv_slot("incomeStatus", "InPoverty"),
    )
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == [("var B", 1)]


def test_collapse_same_shape_unions_unresolved_slots():
    spec_a = _spec(PERSON_SHAPE, "ValA", unresolved_slots=["otherProp"])
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert effective[0].spec.resolved.unresolved_slots == ["otherProp"]


def test_collapse_same_shape_unresolved_slots_empty_when_none_present():
    spec_a = _spec(PERSON_SHAPE, "ValA")
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert effective[0].spec.resolved.unresolved_slots == []


def test_collapse_same_shape_unresolved_slots_excludes_axis_bound_on_merged_spec():
    spec_a = _spec(PERSON_SHAPE, "ValA", unresolved_slots=["constraintProp"])
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b], identity_version="spec1")

    merged = effective[0]
    assert isinstance(merged.spec.resolved.slots[0].binding, BindingSet)
    assert merged.spec.resolved.unresolved_slots == []


def test_collapse_same_shape_spec_id_recomputed():
    spec_a = _spec(PERSON_SHAPE, "ValA")
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b], identity_version="spec1")

    merged_id = effective[0].spec.spec_id
    assert merged_id != spec_a.spec_id
    assert merged_id != spec_b.spec_id


_FAMILY_LABEL = "Under-five mortality rate"
_FEMALE_NAME = "Under-five mortality rate, female"
_RECIPIENT = "DevelopmentFinanceRecipient"


def _named_member_region(slot: Slot, sv_dcid: str, name: str, index: int, *places: str):
    slot_key = SlotKey(axis=slot.key.axis, property=slot.key.property, label=slot.key.label)
    shape = PERSON_SHAPE.model_copy(update={"label": _FAMILY_LABEL, "slot_keys": [slot_key]})
    spec = build_spec(
        identity_version="spec1",
        composite=None,
        open_roles=(),
        measure_elected_properties=frozenset(),
        shape=shape,
        slots=[slot],
        stat_vars=[
            StatVar(
                ref=_gr(sv_dcid, name),
                shape_id=shape.shape_id,
                slot_values=[],
                constraint_properties=[],
            )
        ],
        entities=[
            Entity(
                ref=_gr(place),
                role=EntityRoleDirectional(role=_gr(_RECIPIENT), axis="destination"),
            )
            for place in places
        ],
        coverage=CoverageBare(has_data=True),
    )
    assert spec.resolved.shape.label == name
    return region_result(spec, name, earliest_index=index)


def _recipient_slot(place: str) -> Slot:
    return Slot(
        key=SlotKey(axis="where", property=_gr(_RECIPIENT), label="recipient"),
        binding=BindingValue(value=SlotValue(ref=_gr(place), value_kind="entity")),
    )


@pytest.mark.parametrize(
    ("regions", "members", "label"),
    [
        pytest.param(
            [
                _named_member_region(_cv_slot("gender", "Female"), "sv_f", _FEMALE_NAME, 0),
                _named_member_region(_cv_slot("gender", "Male"), "sv_m", "male name", 1),
            ],
            ["sv_f", "sv_m"],
            _FAMILY_LABEL,
            id="two-series",
        ),
        pytest.param(
            [
                _named_member_region(
                    _recipient_slot("country/KEN"), "sv_f", _FEMALE_NAME, 0, "country/KEN"
                ),
                _named_member_region(
                    _recipient_slot("country/ETH"), "sv_f", _FEMALE_NAME, 1, "country/ETH"
                ),
            ],
            ["sv_f"],
            _FEMALE_NAME,
            id="one-series-two-places",
        ),
    ],
)
def test_a_merged_reading_is_labelled_for_the_members_it_serves(regions, members, label):
    """Two series merged read as the shape's label; one series over two places keeps its name."""
    effective, residual = collapse_same_shape(regions, identity_version="spec1")

    assert residual == []
    (merged,) = effective
    assert [sv.ref.ref for sv in merged.spec.resolved.members] == members
    assert merged.spec.resolved.shape.label == label


def test_collapse_same_shape_earliest_index_is_min():
    spec_a = _spec(PERSON_SHAPE, "ValA")
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=2)
    r_b = region_result(spec_b, "var B", earliest_index=0)

    effective, _ = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert effective[0].earliest_index == 0


def test_collapse_same_shape_passthrough_single_region():
    spec_a = _spec(PERSON_SHAPE, "ValA")
    r_a = region_result(spec_a, "var A")

    effective, residual = collapse_same_shape([r_a], identity_version="spec1")

    assert len(effective) == 1
    assert effective[0] is r_a
    assert residual == []
