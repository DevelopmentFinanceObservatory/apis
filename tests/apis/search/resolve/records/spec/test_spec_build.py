"""Tests denominator refs and unresolved flags in the wire `Shape`."""

from __future__ import annotations

from dataclasses import replace

import pytest

from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.measure_election import (
    StatedMembers,
    identity_family,
    identity_query,
    index_decides_membership,
    source_binding,
    walk_key,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    WalkedMembers,
    stated_members,
)
from dfo_apis.search.models.spec.coverage import (
    CoverageBare,
)
from dfo_apis.search.models.spec.resolved_facts import (
    MembersNotStated,
    RoleAxisFact,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.spec_id import mint_identity
from dfo_apis.search.models.terms.entity import (
    Entity,
    EntityGroup,
    EntityRoleDirectional,
)
from dfo_apis.search.models.terms.grammar import (
    BindingUnbound,
    BindingValue,
    GraphRef,
    Slot,
    SlotKey,
    SlotValue,
)
from dfo_apis.search.models.terms.statvar import (
    DateRange,
    StatVar,
)
from dfo_apis.search.resolve.records.spec.spec_build import (
    NamedGroup,
    _shared_qualifiers,
    build_spec,
)
from dfo_apis.search.resolve.records.spec.spec_parts import (
    NO_MEASURE_LABEL,
    MeasureLabel,
    RoleAxisFactInput,
    build_shape_model,
    build_stat_vars,
    pair_slot_drafts,
    spec_named_groups,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import antichain_minimal_rows
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from dfo_data_tools.indexes.statvar_members.digest import member_family_of
from tests.data_tools.indexes.code_index.aid_identity import (
    CRS_MEMBER_COUNT,
    CRS_MEMBERS_WITHOUT_MODALITY,
    IMPUTED_PROVENANCE,
    education_aid_identity,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _shape_draft(*, meas_denom_dcid: str | None, meas_denom_unresolved: bool) -> ShapeDraft:
    return ShapeDraft(
        shape_id="test_shape",
        label="test shape",
        pop_type_dcid="EconomicActivity",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=meas_denom_dcid,
        slot_keys=(),
        meas_denom_unresolved=meas_denom_unresolved,
    )


def _registry_members(group: str) -> list[str]:
    """The members the membership registry lists for `group` under its default projection,
    sorted: what a group whose role binds the group's total serves (`EntityGroup.members`)."""
    held = shared_membership_policy().members(group).members
    assert isinstance(held, tuple) and held, group
    return sorted(held)


class TestBuildShapeModelDenominator:
    def test_dcid_bearing_unresolved_denominator_yields_its_ref_and_the_flag(self):
        """A dcid-bearing ProvisionalNode target (meas_denom_dcid set and
        meas_denom_unresolved True) surfaces its dcid on the wire ref same as
        any other denominator. measurement_denominator_unresolved is the
        signal that the graph defines no real StatVar for that dcid. Only
        the identity core (engine.shape.identity_shape_for) drops the dcid."""
        shape_draft = _shape_draft(meas_denom_dcid="PerCapita", meas_denom_unresolved=True)

        shape = build_shape_model(
            shape_draft, slot_keys=[], five_tuple_refs={}, member_count=1, members=None
        )

        assert shape.measurement_denominator == GraphRef(ref="PerCapita", label="PerCapita")
        assert shape.measurement_denominator_unresolved is True

    def test_dcid_less_unresolved_denominator_yields_no_ref_but_the_flag(self):
        shape_draft = _shape_draft(meas_denom_dcid=None, meas_denom_unresolved=True)

        shape = build_shape_model(
            shape_draft, slot_keys=[], five_tuple_refs={}, member_count=1, members=None
        )

        assert shape.measurement_denominator is None
        assert shape.measurement_denominator_unresolved is True

    def test_resolved_denominator_yields_its_graphref(self):
        shape_draft = _shape_draft(meas_denom_dcid="Count_Person", meas_denom_unresolved=False)

        shape = build_shape_model(
            shape_draft, slot_keys=[], five_tuple_refs={}, member_count=1, members=None
        )

        assert shape.measurement_denominator == GraphRef(ref="Count_Person", label="Count_Person")
        assert shape.measurement_denominator_unresolved is False

    def test_absent_denominator_yields_no_ref_and_no_flag(self):
        shape_draft = _shape_draft(meas_denom_dcid=None, meas_denom_unresolved=False)

        shape = build_shape_model(
            shape_draft, slot_keys=[], five_tuple_refs={}, member_count=1, members=None
        )

        assert shape.measurement_denominator is None
        assert shape.measurement_denominator_unresolved is False


def _stat_vars(n: int) -> list[StatVar]:
    return [
        StatVar(
            ref=GraphRef(ref=f"sv{i}", label=f"SV {i}"),
            shape_id="test-shape",
            slot_values=[],
            constraint_properties=[],
        )
        for i in range(n)
    ]


class TestBuildSpecStatVars:
    """`build_spec` holds every served member off the wire and states their counts and the
    dates they serve."""

    def _shape(self):
        shape_draft = _shape_draft(meas_denom_dcid=None, meas_denom_unresolved=False)
        return build_shape_model(
            shape_draft, slot_keys=[], five_tuple_refs={}, member_count=250, members=None
        )

    def _build(self, stat_vars: list[StatVar], **kwargs) -> Spec:
        return build_spec(
            composite=None,
            open_roles=(),
            measure_elected_properties=frozenset(),
            shape=self._shape(),
            slots=[],
            stat_vars=stat_vars,
            entities=[],
            coverage=CoverageBare(has_data=True),
            **kwargs,
        )

    def test_every_member_is_held_and_counted(self):
        stat_vars = _stat_vars(2050)

        spec = self._build(stat_vars)

        assert spec.resolved.members == tuple(stat_vars)
        assert len(spec.resolved.sentence_facts.members) == 2050
        assert spec.resolved.stat_vars.member_count == 2050

    def test_a_spec_rebuilt_from_its_wire_form_refuses_its_members_and_facts(self):
        spec = self._build(_stat_vars(3))

        rebuilt = Spec.model_validate(spec.model_dump())

        assert rebuilt == spec
        with pytest.raises(MembersNotStated):
            rebuilt.resolved.members  # noqa: B018 -- the read raises
        with pytest.raises(MembersNotStated):
            rebuilt.resolved.sentence_facts  # noqa: B018 -- the read raises

    @pytest.mark.parametrize(
        ("ranges", "served"),
        [
            pytest.param(
                [DateRange(start="2015", end="2020"), DateRange(start="2010", end="2018"), None],
                DateRange(start="2010", end="2020"),
                id="earliest-start-latest-end",
            ),
            pytest.param([DateRange(start="2015"), None], DateRange(start="2015"), id="start-only"),
            pytest.param([None, None], None, id="none-served"),
        ],
    )
    def test_the_served_date_range_spans_every_members_range(self, ranges, served):
        stat_vars = [
            stat_var.model_copy(update={"data_date_range": date_range})
            for stat_var, date_range in zip(_stat_vars(len(ranges)), ranges, strict=True)
        ]

        assert self._build(stat_vars).resolved.stat_vars.data_date_range == served

    @pytest.mark.parametrize(
        ("dcids", "codes"),
        [
            pytest.param(
                [
                    "Amount_FinancialFlow_ServicingPayment_IDSDebtorTypeGG_Nominal",
                    "Amount_FinancialFlow_ServicingPayment_IDSDebtorTypeGG_ByCreditor_Nominal",
                ],
                [
                    {
                        "provenance": "provenance/WorldBankInternationalDebtStatistics",
                        "code": "DT.TDS.DEGG.CD",
                    }
                ],
                id="two-members-one-code",
            ),
            pytest.param(["sv0"], None, id="no-code-no-key"),
        ],
    )
    def test_the_served_members_publisher_codes_are_listed_once_or_left_off_the_wire(
        self, dcids, codes
    ):
        stat_vars = [
            sv.model_copy(update={"ref": GraphRef(ref=dcid, label=dcid)})
            for sv, dcid in zip(_stat_vars(len(dcids)), dcids, strict=True)
        ]

        wire = self._build(stat_vars).model_dump(mode="json")["resolved"]["stat_vars"]

        assert wire.get("source_codes") == codes

    def test_an_open_role_counts_the_parties_beside_the_totals_of_the_code_index(self):
        parties = get_index().parties
        totals = [dcid for dcid, row in parties.items() if row.kind_over("origin") == "total"][:2]
        members = [dcid for dcid, row in parties.items() if row.kind_over("origin") == "party"][:3]
        population = frozenset((*totals, *members))

        spec = self._build(
            _stat_vars(1),
            role_axis_facts=[RoleAxisFactInput(role="origin", member_dcids=population)],
        )

        # The index's first parties are organisations: the Adaptation Fund, a multilateral,
        # among them.
        assert spec.resolved.role_axis_facts == [
            RoleAxisFact(
                role="origin",
                member_count=3,
                members_available=True,
                holds_multilaterals="AdaptationFund" in members,
            )
        ]

    def test_a_walk_of_the_identitys_own_query_states_the_served_count_and_family(self):
        """The shape is built with an admitted population of 250. A walk of the identity's
        own query states the mint's served count, and the digest and size of its family of
        three; a walk of another query states neither, and the shape keeps its count."""
        unwalked = self._build(_stat_vars(3))
        identity = unwalked.definition.identity
        assert not index_decides_membership(identity)
        family = ["sv0", "sv1", "sv2"]
        stated = StatedMembers(served_count=2, family=member_family_of(family))
        own = WalkedMembers(key=walk_key(identity_query(identity)), stated=stated)
        other_key = (*own.key[:2], frozenset({"origin"}), own.key[3])
        open_key = (*own.key[:3], frozenset({"origin"}))

        def statement(spec: Spec) -> tuple[int | None, str | None, int]:
            resolved = spec.resolved
            return (
                resolved.stat_vars.served_count,
                resolved.shape.member_digest,
                resolved.shape.member_count,
            )

        assert statement(self._build(_stat_vars(3), walked=own)) == (2, stated.family.digest, 3)
        assert statement(unwalked) == (None, None, 250)
        assert statement(self._build(_stat_vars(3), walked=replace(own, key=other_key))) == (
            None,
            None,
            250,
        )
        assert statement(self._build(_stat_vars(3), walked=replace(own, key=open_key))) == (
            None,
            None,
            250,
        )


def test_a_slot_pairs_with_its_draft_by_property_and_a_slot_without_one_by_axis():
    """The where, when and source slots carry no property. Each takes the draft on its own
    axis, so a source binding leaves the where slot its place."""
    slot_keys = (
        SlotKeyDraft(axis="how", property_dcid="flowType", label="flow type"),
        SlotKeyDraft(axis="how", property_dcid="sector", label="sector"),
        SlotKeyDraft(axis="where", property_dcid=None, label="place"),
        SlotKeyDraft(axis="when", property_dcid=None, label="time window"),
        SlotKeyDraft(axis="source", property_dcid=None, label="data source"),
    )
    place = SlotBindingDraft(
        axis="where", property_dcid=None, kind="value", value_dcids=["country/IND"]
    )
    flow = SlotBindingDraft(
        axis="how", property_dcid="flowType", kind="value", value_dcids=["Grant"]
    )
    source = source_binding("provenance/Named")

    pairs = pair_slot_drafts(slot_keys, [place, flow, source])

    assert [key for key, _draft in pairs] == list(slot_keys)
    assert [draft for _key, draft in pairs] == [flow, None, place, None, source]


class TestStatedMembers:
    """What a Spec states of the mint's members (`stated_members`): the family the code index
    resolves for its identity, else the one the walk of its own query settled."""

    @pytest.mark.parametrize(
        ("omitted", "rows"),
        [
            pytest.param((), CRS_MEMBER_COUNT, id="every_slot"),
            pytest.param(
                ("crsCooperationModality",),
                CRS_MEMBERS_WITHOUT_MODALITY,
                id="a_subset_identity_holds_the_rows_declaring_its_slots_alone",
            ),
        ],
    )
    def test_an_index_family_states_its_antichain_count_and_every_rows_digest(self, omitted, rows):
        """An identity leaving a slot out, as a breakdown decision mints it, resolves the
        rows that declare none of it (`measure_election.identity_family`)."""
        document = education_aid_identity()
        document["slots"] = [slot for slot in document["slots"] if slot["property"] not in omitted]
        _, identity = mint_identity(document)
        family = identity_family(identity)
        assert family is not None and len(family.rows) == rows
        assert all(row.constraint_properties.keys().isdisjoint(omitted) for row in family.rows)

        assert stated_members(identity, None) == StatedMembers(
            served_count=len(antichain_minimal_rows(get_index(), family.rows)),
            family=member_family_of(row.dcid for row in family.rows),
        )

    def test_an_identity_the_index_resolves_no_family_for_states_none(self):
        """The index resolves no family for the education-aid identity naming the imputed
        dataset, so Search states none."""
        _, imputed = mint_identity(education_aid_identity(source=IMPUTED_PROVENANCE))

        assert stated_members(imputed, None) is None

    def test_an_identity_the_index_does_not_resolve_states_only_its_own_walk(self):
        document = education_aid_identity()
        document["shape"]["population_type"] = "EconomicActivity"
        _, identity = mint_identity(document)
        stated = StatedMembers(served_count=1, family=member_family_of(["Amount_EconomicActivity"]))
        walked = WalkedMembers(key=walk_key(identity_query(identity)), stated=stated)
        _, other_identity = mint_identity(education_aid_identity())
        elsewhere = replace(walked, key=walk_key(identity_query(other_identity)))

        assert stated_members(identity, None) is None
        assert stated_members(identity, walked) == stated
        assert stated_members(identity, elsewhere) is None


def _constraint_arcs(**constraints: str) -> dict:
    return {
        "constraintProperties": {"nodes": [{"dcid": p} for p in constraints]},
        **{p: {"nodes": [{"dcid": v}]} for p, v in constraints.items()},
    }


_FEMALE_URBAN_ARCS = {
    "Count_Person_Female_Urban": _constraint_arcs(
        placeOfResidenceClassification="Urban", gender="Female"
    ),
    "Count_Person_Female": _constraint_arcs(gender="Female"),
    "Count_Person": _constraint_arcs(),
}


def _gender_slots() -> list[Slot]:
    return [
        Slot(
            key=SlotKey(axis="how", property=GraphRef(ref="gender", label="gender"), label="g"),
            binding=BindingValue(
                value=SlotValue(ref=GraphRef(ref="Female", label="Female"), value_kind="enum_value")
            ),
            expansion=None,
        ),
        Slot(
            key=SlotKey(
                axis="how",
                property=GraphRef(
                    ref="placeOfResidenceClassification", label="placeOfResidenceClassification"
                ),
                label="u",
            ),
            binding=BindingUnbound(),
            expansion=None,
        ),
    ]


def _aid_type_slot(code: str) -> Slot:
    """A how slot binding DAC1 aid type `code`, labelled as the code index labels it."""
    row = get_index().code_by_dcid(code)
    assert row is not None
    return Slot(
        key=SlotKey(
            axis="how", property=GraphRef(ref="dac1AidType", label="aid type"), label="aid type"
        ),
        binding=BindingValue(
            value=SlotValue(ref=GraphRef(ref=code, label=row.label), value_kind="enum_value")
        ),
        expansion=None,
    )


@pytest.mark.parametrize(
    ("code", "shape_qualifier"),
    [
        pytest.param("DAC1AidType1010", "official development assistance", id="1010"),
        pytest.param("DAC1AidType1015", "bilateral ODA", id="1015"),
        pytest.param("DAC1AidType2000", "multilateral ODA", id="2000"),
    ],
)
def test_the_concept_of_a_dac1_provider_scope_names_the_total_it_scopes(
    code: str, shape_qualifier: str
):
    """DAC1's total ODA and its bilateral and multilateral ODA name one concept, total ODA's,
    since the provider options state the scope; the shape label keeps each code's own."""
    slots = [_aid_type_slot(code)]

    assert _shared_qualifiers(NO_MEASURE_LABEL, slots, None, index=get_index()) == (
        [shape_qualifier],
        ["official development assistance"],
    )


def test_a_value_the_measure_label_names_leaves_the_shape_label_and_keeps_the_concept():
    """A label naming the bound code says it already, so the shape label does not repeat it
    ("climate finance gross disbursements" stays bare for the climate objective's total),
    and the concept label still names what the series count."""
    slots = [_aid_type_slot("DAC1AidType1015")]
    label = MeasureLabel("bilateral ODA", [], (("dac1AidType", "DAC1AidType1015"),))

    assert _shared_qualifiers(label, slots, None, index=get_index()) == (
        [],
        ["official development assistance"],
    )


class TestConstraintProperties:
    """Each StatVar lists every constraint property it asserts, bound or not."""

    def _built(self) -> dict[str, StatVar]:
        refs = [GraphRef(ref=dcid, label=dcid) for dcid in _FEMALE_URBAN_ARCS]
        member_facts = {sv: ArcsMemberFacts(arcs) for sv, arcs in _FEMALE_URBAN_ARCS.items()}
        stat_vars = build_stat_vars(refs, "s", _gender_slots(), member_facts=member_facts)
        return {sv.ref.ref: sv for sv in stat_vars}

    def test_a_member_lists_an_unbound_constraint_that_slot_values_omits(self):
        urban = self._built()["Count_Person_Female_Urban"]

        assert urban.constraint_properties == ["gender", "placeOfResidenceClassification"]
        assert [sv.key.property.ref for sv in urban.slot_values if sv.key.property] == ["gender"]

    def test_the_root_lists_only_its_bound_constraint(self):
        assert self._built()["Count_Person_Female"].constraint_properties == ["gender"]

    def test_a_statvar_without_constraints_lists_none(self):
        assert self._built()["Count_Person"].constraint_properties == []

    @pytest.mark.parametrize(
        ("source", "dcid", "facts"),
        [
            pytest.param("member_facts", "Count_Person_Female_Urban", {}, id="no-member-facts"),
            pytest.param("arcs_by_sv", "Count_Person_Female_Urban", {}, id="no-arcs-by-sv"),
            pytest.param(
                "member_facts",
                "sv_empty",
                {"sv_empty": ArcsMemberFacts({})},
                id="empty-member-facts",
            ),
            pytest.param("arcs_by_sv", "sv_empty", {"sv_empty": {}}, id="empty-arcs-by-sv"),
        ],
    )
    def test_a_statvar_with_no_facts_lists_null_rather_than_reading_as_the_root(
        self, source, dcid, facts
    ):
        """An empty list would match a root's value-bound slots, so unknown constraints are null."""
        refs = [GraphRef(ref=dcid, label="urban")]

        (stat_var,) = build_stat_vars(refs, "s", _gender_slots(), **{source: facts})

        assert stat_var.constraint_properties is None
        assert stat_var.slot_values == []


class TestBuildSpecEntityGroups:
    """A role whose entities are exactly a named group's members serves the group on
    `resolved.entity_groups`."""

    _BALTIC = NamedGroup(
        label="Baltic states",
        dcid=None,
        member_dcids=frozenset({"country/EST", "country/LTU", "country/LVA"}),
    )

    def _spec(self, origin_dcids: list[str], *, named_groups: tuple[NamedGroup, ...]):
        origin = EntityRoleDirectional(
            role=GraphRef(ref="financingProvider", label="donor"), axis="origin"
        )
        destination = EntityRoleDirectional(
            role=GraphRef(ref="financingRecipient", label="recipient"), axis="destination"
        )
        entities = [Entity(ref=GraphRef(ref=d, label=d), role=origin) for d in origin_dcids]
        entities.append(Entity(ref=GraphRef(ref="country/ETH", label="Ethiopia"), role=destination))
        return build_spec(
            composite=None,
            open_roles=(),
            measure_elected_properties=frozenset(),
            shape=build_shape_model(
                _shape_draft(meas_denom_dcid=None, meas_denom_unresolved=False),
                slot_keys=[],
                five_tuple_refs={},
                member_count=1,
                members=None,
            ),
            slots=[],
            stat_vars=_stat_vars(1),
            entities=entities,
            coverage=CoverageBare(has_data=True),
            named_groups=named_groups,
        )

    @pytest.mark.parametrize("reverse", [False, True], ids=["as-listed", "reversed"])
    @pytest.mark.parametrize(
        "other_dcid", ["undata-geo/G99999999", None], ids=["other-has-a-node", "other-has-none"]
    )
    def test_of_groups_with_one_member_list_a_role_carries_the_first_by_dcid(
        self, reverse, other_dcid
    ):
        """Of groups with the same members, one with a node wins over one without, then
        the first by dcid, in either order."""
        baltic = replace(self._BALTIC, dcid="undata-geo/G00000000")
        other = replace(self._BALTIC, dcid=other_dcid, label="Baltic rim")
        groups = (other, baltic) if reverse else (baltic, other)

        spec = self._spec(sorted(baltic.member_dcids), named_groups=groups)

        assert spec.resolved.entity_groups == {
            "origin": EntityGroup(ref=baltic.dcid, label=baltic.label)
        }

    def test_a_grouped_role_mints_the_ungrouped_spec_id_and_states_its_group(self):
        members = ["country/LVA", "country/EST", "country/LTU"]

        grouped = self._spec(members, named_groups=(self._BALTIC,))
        ungrouped = self._spec(members, named_groups=())

        expected = {"origin": EntityGroup(ref=None, label="Baltic states")}
        assert grouped.spec_id == ungrouped.spec_id
        assert grouped.definition.identity == ungrouped.definition.identity
        assert grouped.resolved.entity_groups == expected
        assert ungrouped.resolved.entity_groups is None

    @pytest.mark.parametrize("entity_type", ["UNGeoRegion", None])
    def test_a_group_serves_the_type_of_its_node(self, entity_type):
        baltic = replace(self._BALTIC, dcid="undata-geo/G00000000", entity_type=entity_type)

        spec = self._spec(sorted(baltic.member_dcids), named_groups=(baltic,))

        assert spec.resolved.entity_groups == {
            "origin": EntityGroup(
                ref="undata-geo/G00000000", label="Baltic states", entity_type=entity_type
            )
        }
        assert spec_named_groups(spec) == (baltic,)
        assert spec.spec_id == self._spec(sorted(baltic.member_dcids), named_groups=()).spec_id

    @pytest.mark.parametrize(
        "origin_dcids",
        [
            pytest.param(["country/EST", "country/LVA"], id="fewer_members"),
            pytest.param(
                ["country/EST", "country/LTU", "country/LVA", "country/FIN"], id="extra_entity"
            ),
        ],
    )
    def test_a_role_that_is_not_exactly_the_members_carries_no_group(self, origin_dcids):
        spec = self._spec(origin_dcids, named_groups=(self._BALTIC,))

        assert spec.resolved.entity_groups is None

    @pytest.mark.parametrize(
        ("origin_dcids", "total"),
        [
            pytest.param(["GroupOfSeven"], "GroupOfSeven", id="the-total"),
            pytest.param(["country/CAN", "country/FRA"], None, id="the-members"),
        ],
    )
    def test_a_role_binding_a_groups_total_names_the_total(self, origin_dcids, total):
        """A role binding exactly the total a dataset publishes for a group carries the group
        with that total, under the code index's label for it. A role binding the members
        carries it with none and keeps the total aside (`ResolvedSpec.group_totals`), so the
        one group a same-shape merge rebuilds from it still has the total."""
        g7 = NamedGroup(
            label="G7",
            dcid=None,
            member_dcids=frozenset({"country/CAN", "country/FRA"}),
            total="GroupOfSeven",
        )

        spec = self._spec(origin_dcids, named_groups=(g7,))

        assert spec.resolved.entity_groups == {
            "origin": EntityGroup(
                ref=None,
                label="G7" if total is None else "Group of Seven",
                total=total,
                members=None if total is None else _registry_members("GroupOfSeven"),
                # The G7's members are countries.
                holds_multilaterals=None if total is None else False,
            )
        }
        assert spec.resolved.group_totals == ({} if total else {"origin": "GroupOfSeven"})
        assert [group.total for group in spec_named_groups(spec)] == ["GroupOfSeven"]

    def test_a_role_names_each_set_it_binds_whole(self):
        """A role binding a group's members beside another place carries no group and
        names the set, which `spec_named_groups` returns."""
        whole = [*sorted(self._BALTIC.member_dcids), "country/FIN"]

        beside = self._spec(whole, named_groups=(self._BALTIC,))
        partial = self._spec(whole[1:], named_groups=(self._BALTIC,))

        assert beside.resolved.entity_groups is None
        assert beside.resolved.named_sets == (
            ("origin", EntityGroup(ref=None, label="Baltic states"), self._BALTIC.member_dcids),
        )
        assert spec_named_groups(beside) == (self._BALTIC,)
        assert partial.resolved.named_sets == ()

    def test_a_role_does_not_name_a_set_it_binds_at_its_node(self):
        """A role binding a set's node beside every member of the set serves the set at
        its node. The members came from other names, so the set is none of its named
        sets."""
        baltic = replace(self._BALTIC, dcid="undata-geo/G00000000")

        spec = self._spec([*sorted(baltic.member_dcids), baltic.dcid], named_groups=(baltic,))

        assert spec.resolved.named_sets == ()
