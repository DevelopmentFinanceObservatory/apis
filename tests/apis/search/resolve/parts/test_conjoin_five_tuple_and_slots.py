"""Tests five-tuple grouping and single-slot merge behaviour, including option unions and caps."""

from __future__ import annotations

import dataclasses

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
from dfo_apis.search.resolve.parts.merged_parts import five_tuple_key
from dfo_apis.search.resolve.parts.same_shape import collapse_same_shape
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_apis.search.resolve.records.spec.spec_build import build_spec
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
    """Build options for one constraint slot."""
    return SlotOptions(
        key=SlotKey(axis="what", property=_gr(prop), label=prop),
        options=[SlotOption(value=SlotValue(ref=_gr(d), value_kind="enum_value")) for d in dcids],
        truncated=truncated,
        source="observed",
    )


def _spec_with_extra_slots(shape, constraint_val: str, *extra_slots, sv_dcid: str = "test_sv"):
    """Build a spec with extra slots to test unbound-slot roster merging (#590)."""
    return build_spec(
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


# ---------------------------------------------------------------------------
# five_tuple_key
# ---------------------------------------------------------------------------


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
    """A denominator arc naming a dangling ProvisionalNode target still
    carries that target's dcid (see Shape.measurement_denominator's own
    docstring). The key carries it as a separate element alongside
    measurement_denominator_unresolved."""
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
    """A denominator-absent shape and one whose denominator names a dangling
    reference must not collapse to the same key just because both surface a
    None-ish denominator to a caller that only reads the dcid."""
    absent = _spec(_shape("EconomicActivity", "amount"), "any")
    unresolved = _spec(
        _shape("EconomicActivity", "amount", denom="PerCapita", denom_unresolved=True), "any"
    )
    assert five_tuple_key(absent) != five_tuple_key(unresolved)


def test_five_tuple_key_distinguishes_absent_from_dcid_less_unresolved_denominator():
    """A denominator arc that is present but whose dangling target carries no
    dcid of its own reads measurement_denominator.dcid as None, the same as
    an absent denominator arc -- the two are indistinguishable by dcid alone
    on either side of the comparison. Only measurement_denominator_unresolved
    tells them apart."""
    absent = _spec(_shape("EconomicActivity", "amount"), "any")
    dcid_less_unresolved = _spec(_shape("EconomicActivity", "amount", denom_unresolved=True), "any")
    assert five_tuple_key(absent) != five_tuple_key(dcid_less_unresolved)


def test_five_tuple_key_distinguishes_unresolved_from_resolved_same_dcid():
    """Two shapes whose measurement_denominator names the same dcid must
    still produce different keys when one is a resolved StatVar and the
    other is a dangling ProvisionalNode target. The dcid alone cannot tell
    them apart. Only the flag can."""
    resolved = _spec(_shape("EconomicActivity", "amount", denom="PerCapita"), "any")
    unresolved = _spec(
        _shape("EconomicActivity", "amount", denom="PerCapita", denom_unresolved=True), "any"
    )
    assert five_tuple_key(resolved) != five_tuple_key(unresolved)


def test_collapse_same_shape_does_not_merge_across_denominator_resolution_states():
    """collapse_same_shape groups by five_tuple_key. Two regions that would
    otherwise merge (one differing "what"-axis slot) stay unmerged when they
    disagree on measurement_denominator_unresolved, because they land in
    different five_tuple_key groups and each group of size 1 passes through
    unchanged."""
    shape_resolved = _shape("EconomicActivity", "amount", denom="PerCapita")
    shape_unresolved = _shape(
        "EconomicActivity", "amount", denom="PerCapita", denom_unresolved=True
    )
    spec_a = _spec(shape_resolved, "ValA")
    spec_b = _spec(shape_unresolved, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b])

    assert len(effective) == 2
    assert residual == []


# ---------------------------------------------------------------------------
# collapse_same_shape — single-slot merge
# ---------------------------------------------------------------------------


def test_collapse_same_shape_single_slot_merges():
    """Two definite regions with same five-tuple and one differing value slot → merged."""
    spec_a = _spec(PERSON_SHAPE, "ValA")
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b])

    assert len(effective) == 1
    assert residual == []
    merged = effective[0]
    assert merged.status == "definite"
    merged_binding = merged.spec.resolved.slots[0].binding
    assert isinstance(merged_binding, BindingSet)
    merged_dcids = {ref_dcid(v.ref) for v in merged_binding.values}
    assert merged_dcids == {"ValA", "ValB"}


def test_collapse_same_shape_unions_slot_options():
    """The merged options list must include bound values from both branches."""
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

    effective, residual = collapse_same_shape([r_a, r_b])

    assert len(effective) == 1
    assert residual == []
    merged = effective[0]
    merged_binding = merged.spec.resolved.slots[0].binding
    assert isinstance(merged_binding, BindingSet)
    bound_dcids = {ref_dcid(v.ref) for v in merged_binding.values}

    assert len(merged.spec.resolved.slot_options) == 1
    option_dcids = {ref_dcid(o.value.ref) for o in merged.spec.resolved.slot_options[0].options}
    # Every bound value must appear in its own slot's options.
    assert bound_dcids <= option_dcids
    assert option_dcids == {"ValA", "ValB"}


def test_collapse_same_shape_preserves_entity_options():
    """Donor entity_options is invariant across a same-shape merge group (the
    merge only ever differs on one slot, e.g. the recipient/where axis for
    dev-finance), so it must carry over from the group unchanged rather than
    being reset to [] by build_spec's own entity_options-omitted default."""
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

    effective, _ = collapse_same_shape([r_a, r_b])

    assert len(effective) == 1
    assert effective[0].spec.resolved.entity_options == donor_options


def test_collapse_same_shape_unions_equivalent_readings():
    """A member's equivalent_readings names a twin for that member's own resolved
    StatVar; the merge must carry every member's entry forward, not just
    group[0]'s, since the merged spec's stat_vars span every member's."""
    twin_a = _spec(PERSON_SHAPE, "TwinA", sv_dcid="twin_a_sv")
    twin_b = _spec(PERSON_SHAPE, "TwinB", sv_dcid="twin_b_sv")
    spec_a = _spec(PERSON_SHAPE, "ValA", equivalent_readings=[twin_a])
    spec_b = _spec(PERSON_SHAPE, "ValB", equivalent_readings=[twin_b])
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b])

    merged_twins = effective[0].spec.resolved.equivalent_readings
    assert merged_twins is not None
    assert {t.spec_id for t in merged_twins} == {twin_a.spec_id, twin_b.spec_id}


def test_collapse_same_shape_equivalent_readings_dedupes_by_spec_id():
    """The same twin named by both branches (e.g. both members answer with the
    StatVar the registry pairs with one common twin) contributes once."""
    twin = _spec(PERSON_SHAPE, "Twin", sv_dcid="twin_sv")
    spec_a = _spec(PERSON_SHAPE, "ValA", equivalent_readings=[twin])
    spec_b = _spec(PERSON_SHAPE, "ValB", equivalent_readings=[twin])
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b])

    merged_twins = effective[0].spec.resolved.equivalent_readings
    assert merged_twins is not None
    assert len(merged_twins) == 1


def test_collapse_same_shape_equivalent_readings_none_when_absent():
    spec_a = _spec(PERSON_SHAPE, "ValA")
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b])

    assert effective[0].spec.resolved.equivalent_readings is None


def test_collapse_same_shape_slot_options_dedupe_and_truncated_is_disjunctive():
    """A dcid appearing in both branches' options is not duplicated; truncated is
    true when any contributing branch reported truncated."""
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

    effective, _ = collapse_same_shape([r_a, r_b])

    merged_options = effective[0].spec.resolved.slot_options[0]
    option_dcids = [ref_dcid(o.value.ref) for o in merged_options.options]
    assert option_dcids == ["ValA", "Shared", "ValB"]  # first-seen order, no duplicate
    assert merged_options.truncated is True  # branch B was truncated


def test_union_slot_options_recaps_when_merge_exceeds_search_max_options(search_settings):
    """A merged options list over SEARCH_MAX_OPTIONS is capped and marked truncated."""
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

    effective, residual = collapse_same_shape([r_a, r_b])

    assert len(effective) == 1
    assert residual == []
    merged_options = effective[0].spec.resolved.slot_options[0]
    assert [ref_dcid(o.value.ref) for o in merged_options.options] == ["OptA", "OptB", "OptC"]
    assert merged_options.truncated is True


def test_union_slot_options_under_cap_truncated_is_member_or(search_settings):
    """Below the cap, `truncated` reflects the member flags."""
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

    effective, _residual = collapse_same_shape([r_a, r_b])

    merged_options = effective[0].spec.resolved.slot_options[0]
    assert [ref_dcid(o.value.ref) for o in merged_options.options] == ["ValA", "ValB"]
    assert merged_options.truncated is True  # member B's own flag, not the cap


@pytest.mark.parametrize(
    "asked", [("Alpha", "Beta"), ("Beta", "Alpha")], ids=["identity-order", "reversed"]
)
def test_collapse_same_shape_states_its_set_in_identity_order(asked: tuple[str, str]):
    """The merged BindingSet holds its values in the order the merged identity holds its
    refs, whatever order the parts asked them in, since a resubmit rebuilds the set from
    those refs and must state it alike."""
    first, second = asked
    r_a = region_result(_spec(PERSON_SHAPE, first), "var A", earliest_index=0)
    r_b = region_result(_spec(PERSON_SHAPE, second), "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b])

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
    """A definite region naming one CRS purpose code, or binding a tuple of codes as a
    sector concept's declared grouping, with its qualifier records."""
    slot = (
        _cv_slot("crsPurpose", code)
        if isinstance(code, str)
        else _set_slot("what", "crsPurpose", "crsPurpose", list(code))
    )
    spec = build_spec(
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
        # A union one part recorded selected both, so its broader code stands alone.
        ((_POPULATION, _HIV), (_HIV, _POPULATION), [_POPULATION]),
        # Two parts extraction split ("HIV/AIDS and reproductive health"), neither with a
        # union of its own. The fold is the union, and 130 holds 13040.
        ((_POPULATION, _HIV), (), [_POPULATION]),
        ((_HIV, _POPULATION), (), [_POPULATION]),
        # Codes that do not nest stay a set whatever union was recorded.
        ((_HEALTH, _HIV), (_HEALTH, _HIV), [_HIV, _HEALTH]),
        ((_HEALTH, _HIV), (), [_HIV, _HEALTH]),
        # A set binds its codes as a value binds its one ("health and education aid").
        ((_HEALTH_GROUP, _EDUCATION), (), [_EDUCATION, _HEALTH, _POPULATION]),
        ((_EDUCATION, _HEALTH_GROUP), (), [_EDUCATION, _HEALTH, _POPULATION]),
        (((_EDUCATION, _WATER), _HEALTH_GROUP), (), [_EDUCATION, _HEALTH, _POPULATION, _WATER]),
        ((_HEALTH_GROUP, _HIV), (), [_HEALTH, _POPULATION]),
        # Parts sharing a code would count it in both, so they stay apart.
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
def test_collapse_same_shape_drops_a_merged_value_nested_under_another(
    codes: tuple[str | tuple[str, ...], str | tuple[str, ...]],
    union: tuple[str, ...],
    expected: list[str] | None,
):
    """The fold reads its members as a union, a value as a set of one. A merged code that
    descends from another merged code drops, and one code left binds a value. Parts that
    share a code keep the first and residualise the second."""
    first, second = codes
    r_a = _purpose_region(first, 0, _record("first", _first_code(first), union=union))
    r_b = _purpose_region(second, 1, _record("second", _first_code(second)))

    (merged,), residual = collapse_same_shape([r_a, r_b])

    if expected is None:
        assert (merged, residual) == (r_a, [("part 1", 1)])
        return
    assert residual == []
    binding = merged.spec.resolved.slots[0].binding
    if len(expected) == 1:
        assert isinstance(binding, BindingValue)
        assert ref_dcid(binding.value.ref) == expected[0]
    else:
        assert isinstance(binding, BindingSet)
        assert sorted(ref_dcid(v.ref) for v in binding.values) == sorted(expected)
    # A slot filter states one provenance: grouped only when every part grouped.
    (purpose,) = merged.spec.resolved.trace.slot_filters
    both_grouped = not isinstance(first, str) and not isinstance(second, str)
    assert purpose.provenance == ("declared_grouping" if both_grouped else "text_recognized")


def _first_code(code: str | tuple[str, ...]) -> str:
    return code if isinstance(code, str) else code[0]


@pytest.mark.parametrize(
    ("posted", "codes"),
    [
        ((True, True), (_HIV, _POPULATION)),
        ((True, True), (_POPULATION, _HIV)),
        ((True, False), (_HIV, _POPULATION)),
        ((False, True), (_POPULATION, _HIV)),
    ],
    ids=["both-posted", "both-posted-parent-first", "child-posted", "child-posted-second"],
)
def test_a_posted_identity_keeps_its_code_apart_from_a_parent(
    posted: tuple[bool, bool], codes: tuple[str, str]
):
    """A region answering a dataset_resubmit's posted identity answers the figure its
    identity names, so a fold that would drop its code (HIV/AIDS 13040) under another
    member's parent (130) refuses, and each region answers its own Spec."""
    r_a = dataclasses.replace(
        _purpose_region(codes[0], 0, _record("first", codes[0])), posted_identity=posted[0]
    )
    r_b = dataclasses.replace(
        _purpose_region(codes[1], 1, _record("second", codes[1])), posted_identity=posted[1]
    )

    (kept,), residual = collapse_same_shape([r_a, r_b])

    assert (kept, residual) == (r_a, [("part 1", 1)])


def test_a_posted_parent_absorbs_a_worded_child():
    """A part read from words whose code (13040) nests under a posted identity's (130) folds
    into it: the posted Spec loses no code and the worded part reads the union."""
    r_a = dataclasses.replace(
        _purpose_region(_POPULATION, 0, _record("first", _POPULATION)), posted_identity=True
    )
    r_b = _purpose_region(_HIV, 1, _record("second", _HIV))

    (merged,), residual = collapse_same_shape([r_a, r_b])

    assert residual == []
    binding = merged.spec.resolved.slots[0].binding
    assert isinstance(binding, BindingValue)
    assert ref_dcid(binding.value.ref) == _POPULATION


def test_collapse_same_shape_keeps_every_union_record_of_one_text():
    """Two members' records of one text survive the fold when one recorded a union and the
    other did not, whichever member comes first."""
    plain = _record("HIV/AIDS", _HIV)
    joined = _record("HIV/AIDS", _HIV, union=(_HIV, _POPULATION))
    r_a = _purpose_region(_HIV, 0, plain)
    r_b = _purpose_region(_POPULATION, 1, joined, _record("HIV/AIDS", _HIV))

    (merged,), _ = collapse_same_shape([r_a, r_b])

    assert merged.spec.resolved.trace.query_qualifiers == [plain, joined]
    assert isinstance(merged.spec.resolved.slots[0].binding, BindingValue)


def test_collapse_same_shape_dedupe_same_value():
    """Identical slot value across regions: < 2 distinct refs, so the multislot rule applies."""
    spec_a = _spec(PERSON_SHAPE, "SameVal")
    spec_b = _spec(PERSON_SHAPE, "SameVal")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    # < 2 distinct refs → SAME_SHAPE_MULTISLOT rule kicks in
    effective, residual = collapse_same_shape([r_a, r_b])

    assert len(effective) == 1
    assert residual == [("var B", 1)]


def test_collapse_same_shape_folds_absent_vs_unbound_slot_roster():
    """ "population and total population in Kenya" (#590): two regions share
    every bound slot, and differ only in which unbound slots each identity's
    own roster enumerates -- one names incomeStatus and maritalStatus as
    explicitly unbound, the other's roster never mentions them at all. An
    absent slot key and an explicit BindingUnbound one both mean "no
    constraint on this axis", so this must fold into one definite region
    rather than surface as two identical answers, and the fold must carry
    the union roster forward so the wider identity's own editing affordance
    (incomeStatus, maritalStatus) is not dropped."""
    spec_a = _spec(PERSON_SHAPE, "SameVal")
    spec_b = _spec_with_extra_slots(
        PERSON_SHAPE,
        "SameVal",
        _unbound_slot("what", "incomeStatus", "incomeStatus"),
        _unbound_slot("what", "maritalStatus", "maritalStatus"),
    )
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b])

    assert len(effective) == 1
    assert residual == []
    merged_slots = effective[0].spec.resolved.slots
    # No slot became a BindingSet -- nothing actually differed.
    assert all(not isinstance(sl.binding, BindingSet) for sl in merged_slots)
    merged_keys = {(sl.key.axis, sl.key.property.ref) for sl in merged_slots}
    assert ("what", "incomeStatus") in merged_keys
    assert ("what", "maritalStatus") in merged_keys


def test_collapse_same_shape_does_not_fold_unbound_against_a_real_bound_value():
    """The direction #590 warns against: one region leaves a slot explicitly
    unbound (open to the whole taxonomy) while the other binds that same
    slot to one specific value. These are not the same "no constraint"
    state -- a bound value narrows the answer -- so they must NOT fold, even
    though both look like a harmless roster difference at a glance. Folding
    here would silently drop the narrower part's own constraint."""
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

    effective, residual = collapse_same_shape([r_a, r_b])

    # Refused merge: group[0] stands alone in `effective` and "var B" is
    # named in residual -- conjoin.py's _group_definite_regions reads this
    # residual to keep both members as their own separate parts.
    assert len(effective) == 1
    assert residual == [("var B", 1)]


def test_collapse_same_shape_unions_unresolved_slots():
    """One member's own unresolved_slots (an axis its resolved StatVar
    asserted but the graph could not read) survives into the merged spec
    even though the other member reports none."""
    spec_a = _spec(PERSON_SHAPE, "ValA", unresolved_slots=["otherProp"])
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b])

    assert effective[0].spec.resolved.unresolved_slots == ["otherProp"]


def test_collapse_same_shape_unresolved_slots_empty_when_none_present():
    """No group member reports an unresolved axis: the merged spec reports none."""
    spec_a = _spec(PERSON_SHAPE, "ValA")
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b])

    assert effective[0].spec.resolved.unresolved_slots == []


def test_collapse_same_shape_unresolved_slots_excludes_axis_bound_on_merged_spec():
    """A property landing in unresolved_slots is excluded once the merge
    itself binds that same axis, even if a member's own spec named it."""
    spec_a = _spec(PERSON_SHAPE, "ValA", unresolved_slots=["constraintProp"])
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b])

    merged = effective[0]
    assert isinstance(merged.spec.resolved.slots[0].binding, BindingSet)
    assert merged.spec.resolved.unresolved_slots == []


def test_collapse_same_shape_spec_id_recomputed():
    """Merged spec has a new spec_id distinct from either input spec."""
    spec_a = _spec(PERSON_SHAPE, "ValA")
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, _ = collapse_same_shape([r_a, r_b])

    merged_id = effective[0].spec.spec_id
    assert merged_id != spec_a.spec_id
    assert merged_id != spec_b.spec_id


_FAMILY_LABEL = "Under-five mortality rate"
_FEMALE_NAME = "Under-five mortality rate, female"
_RECIPIENT = "DevelopmentFinanceRecipient"


def _named_member_region(slot: Slot, sv_dcid: str, name: str, index: int, *places: str):
    """A definite region of one member named `name`, on a shape labelled `_FAMILY_LABEL`."""
    slot_key = SlotKey(axis=slot.key.axis, property=slot.key.property, label=slot.key.label)
    shape = PERSON_SHAPE.model_copy(update={"label": _FAMILY_LABEL, "slot_keys": [slot_key]})
    spec = build_spec(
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
    """Each part serves one named series, so each part's label is that series' name. Two
    series merged read as the shape was labelled before either part named its own series,
    and one series merged over two places keeps its name."""
    effective, residual = collapse_same_shape(regions)

    assert residual == []
    (merged,) = effective
    assert [sv.ref.ref for sv in merged.spec.resolved.members] == members
    assert merged.spec.resolved.shape.label == label


def test_collapse_same_shape_earliest_index_is_min():
    """Merged region's earliest_index is the minimum of the group."""
    spec_a = _spec(PERSON_SHAPE, "ValA")
    spec_b = _spec(PERSON_SHAPE, "ValB")
    # r_b has earliest_index=0, r_a has earliest_index=2
    r_a = region_result(spec_a, "var A", earliest_index=2)
    r_b = region_result(spec_b, "var B", earliest_index=0)

    effective, _ = collapse_same_shape([r_a, r_b])

    assert effective[0].earliest_index == 0


def test_collapse_same_shape_passthrough_single_region():
    """A single definite region passes through unchanged (no merge)."""
    spec_a = _spec(PERSON_SHAPE, "ValA")
    r_a = region_result(spec_a, "var A")

    effective, residual = collapse_same_shape([r_a])

    assert len(effective) == 1
    assert effective[0] is r_a
    assert residual == []
