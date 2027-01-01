from __future__ import annotations

import hashlib
from typing import ClassVar

import pytest
import rfc8785
from dfo_spec_kit import identity as _identity_core
from dfo_spec_kit.identity import IdentityError

from dfo_apis.search.models.spec.spec_id import (
    bound_facet_axes,
    build_identity_projection,
    build_spec_identity,
    compute_spec_id,
    mint_identity,
    slot_binding_member,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
    EntityGroup,
    EntityRoleDirectional,
    EntityRoleSubject,
)
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
    BindingUnbound,
    BindingValue,
    GraphRef,
    Slot,
    SlotKey,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityCurrencyRole,
    IdentityFacetBinding,
    IdentityFacetValueAbsent,
    IdentityFacetValueNationalCurrency,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.vocab import (
    Axis,
)
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)
from tests.apis.search.support._base_identity import DECLARING_SHAPE, shape_for

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _slot_key(axis: Axis, prop_dcid: str | None, label: str = "") -> SlotKey:
    return SlotKey(
        axis=axis,
        property=GraphRef(ref=prop_dcid, label=label) if prop_dcid else None,
        label=label or prop_dcid or axis,
    )


def _value_slot(axis: Axis, prop_dcid: str | None, value_dcid: str) -> Slot:
    return Slot(
        key=_slot_key(axis, prop_dcid),
        binding=BindingValue(
            value=SlotValue(
                ref=GraphRef(ref=value_dcid, label=value_dcid),
                value_kind="enum_value",
            )
        ),
    )


def _set_slot(axis: Axis, prop_dcid: str | None, value_dcids: list[str]) -> Slot:
    return Slot(
        key=_slot_key(axis, prop_dcid),
        binding=BindingSet(
            values=[
                SlotValue(ref=GraphRef(ref=d, label=d), value_kind="enum_value")
                for d in value_dcids
            ]
        ),
    )


def _unbound_slot(axis: Axis, prop_dcid: str | None) -> Slot:
    return Slot(key=_slot_key(axis, prop_dcid), binding=BindingUnbound())


def _absent_slot(axis: Axis, prop_dcid: str | None) -> Slot:
    return Slot(key=_slot_key(axis, prop_dcid), binding=BindingUnbound())


def _when_slot_value(start: int | None, end: int | None) -> Slot:
    tw = TimeWindow(start_year=start, end_year=end)
    return Slot(
        key=_slot_key("when", None, "time window"),
        binding=BindingValue(value=SlotValue(ref=None, value_kind="time_window", time_window=tw)),
    )


def _subject_entity(dcid: str) -> Entity:
    return Entity(ref=GraphRef(ref=dcid, label=dcid), entity_type=None, role=EntityRoleSubject())


def _directional_entity(dcid: str, axis: RoleAxis, role_dcid: str = "irrelevant") -> Entity:
    return Entity(
        ref=GraphRef(ref=dcid, label=dcid),
        entity_type=None,
        role=EntityRoleDirectional(role=GraphRef(ref=role_dcid, label=role_dcid), axis=axis),
    )


_PIN_SLOTS = [
    _value_slot("what", "DevelopmentFinanceScheme", "ODAGrants"),
    _value_slot("how", "DevelopmentFinancePurpose", "DAC/Health"),
]
_PIN_ENTITIES = [
    _directional_entity("country/USA", "origin", "observationAbout"),
    _directional_entity("country/ETH", "destination", "DevelopmentFinanceRecipient"),
]


def test_pin_known_input_exact_hash() -> None:
    result = compute_spec_id(
        DECLARING_SHAPE, _PIN_SLOTS, identity_version="spec1", entities=_PIN_ENTITIES, open_roles=()
    )
    assert result == "spec_ecd79c14914a8d66bbf557969cdf3fa2"


def test_slot_order_independence() -> None:
    a = _value_slot("what", "PropA", "ValA")
    b = _value_slot("how", "PropB", "ValB")
    c = _value_slot("how", "PropC", "ValC")
    id_abc = compute_spec_id(shape_for("shape"), [a, b, c], identity_version="spec1", open_roles=())
    id_cba = compute_spec_id(shape_for("shape"), [c, b, a], identity_version="spec1", open_roles=())
    id_bac = compute_spec_id(shape_for("shape"), [b, a, c], identity_version="spec1", open_roles=())
    assert id_abc == id_cba == id_bac


def test_served_document_rfc8785_hash_reproduces_spec_id() -> None:
    """The kit's internal sort masks unsorted served slots (#572), so hash the served RFC 8785
    document directly, with Z before A.
    """
    z_first = _value_slot("what", "ZLastProp", "ValZ")
    a_second = _value_slot("how", "AFirstProp", "ValA")
    spec_id, base_identity = build_spec_identity(
        shape_for("shape"), [z_first, a_second], identity_version="spec1", open_roles=()
    )

    assert [s.property for s in base_identity.slots] == ["AFirstProp", "ZLastProp"]

    canonical = rfc8785.dumps(base_identity.model_dump(exclude_none=True))
    digest = hashlib.sha256(canonical).hexdigest()
    assert spec_id == f"spec_{digest[:32]}"


def _assert_served_document_reproduces_spec_id(spec_id: str, base_identity) -> None:
    canonical = rfc8785.dumps(base_identity.model_dump(exclude_none=True))
    digest = hashlib.sha256(canonical).hexdigest()
    assert spec_id == f"spec_{digest[:32]}"


def test_served_multi_dcid_entity_bucket_reproduces_spec_id() -> None:
    slots = [_value_slot("what", "DevelopmentFinanceScheme", "ODAGrants")]
    entities = [
        _directional_entity("country/USA", "destination", "DevelopmentFinanceRecipient"),
        _directional_entity("country/ETH", "destination", "DevelopmentFinanceRecipient"),
        _directional_entity("country/KEN", "destination", "DevelopmentFinanceRecipient"),
    ]
    spec_id, base_identity = build_spec_identity(
        shape_for("directional_roles"),
        slots,
        identity_version="spec1",
        entities=entities,
        open_roles=(),
    )
    assert base_identity.entities["destination"] == ["country/ETH", "country/KEN", "country/USA"]
    _assert_served_document_reproduces_spec_id(spec_id, base_identity)


def test_served_multi_entity_request_reproduces_spec_id() -> None:
    entities = [
        _directional_entity("country/USA", "destination", "DevelopmentFinanceRecipient"),
        _directional_entity("country/KEN", "origin", "observationAbout"),
        _directional_entity("country/ETH", "destination", "DevelopmentFinanceRecipient"),
    ]
    spec_id, base_identity = build_spec_identity(
        shape_for("directional_roles"),
        [],
        identity_version="spec1",
        entities=entities,
        open_roles=(),
    )
    assert base_identity.entities["destination"] == ["country/ETH", "country/USA"]
    assert base_identity.entities["origin"] == ["country/KEN"]
    _assert_served_document_reproduces_spec_id(spec_id, base_identity)


@pytest.mark.parametrize("open_roles", [["origin"], ["origin", "origin"], []])
def test_open_roles_round_trip_to_the_identity_cores_spec_id(open_roles: list[RoleAxis]) -> None:
    entities = [_directional_entity("country/NGA", "destination", "debtor")]
    shape = shape_for("directional_roles")
    spec_id, base_identity = build_spec_identity(
        shape, [], identity_version="spec1", entities=entities, open_roles=open_roles
    )
    document = base_identity.model_dump(mode="json", exclude_none=True)

    assert spec_id == _identity_core.spec_id_from_value(_identity_core.build_projection(document))
    _assert_served_document_reproduces_spec_id(spec_id, base_identity)
    if open_roles:
        assert document["open_roles"] == ["origin"]
        assert (
            spec_id
            != build_spec_identity(
                shape, [], identity_version="spec1", entities=entities, open_roles=()
            )[0]
        )
    else:
        assert "open_roles" not in document


@pytest.mark.parametrize(
    ("entities", "shape", "message"),
    [
        ({"origin": ["country/CHN"]}, None, "entities also binds"),
        ({}, {"kind": "stat_var", "id": "Debt_ByCreditor"}, "pinned shape"),
    ],
)
def test_base_identity_refuses_an_open_role_bound_or_pinned(entities, shape, message) -> None:
    _, base_identity = build_spec_identity(
        shape_for("directional_roles"), [], identity_version="spec1", entities=None, open_roles=()
    )
    document = base_identity.model_dump(mode="json", exclude_none=True)
    document.update(entities=entities, open_roles=["origin"])
    if shape is not None:
        document.update(shape=shape, slots=[])

    with pytest.raises(ValueError, match=message):
        BaseIdentity.model_validate(document)


def test_entity_group_label_is_bounded() -> None:
    EntityGroup(label="x" * 120)
    with pytest.raises(ValueError, match="label"):
        EntityGroup(label="x" * 121)


def test_served_multi_value_slot_reproduces_spec_id() -> None:
    slots = [
        _value_slot("what", "AFirstProp", "ValA"),
        _set_slot(
            "how",
            "DevelopmentFinancePurpose",
            ["DAC/Medicaleducationtraining", "DAC/Healtheducation"],
        ),
    ]
    spec_id, base_identity = build_spec_identity(
        shape_for("directional_roles"), slots, identity_version="spec1", open_roles=()
    )
    set_slot = next(s for s in base_identity.slots if s.property == "DevelopmentFinancePurpose")
    assert isinstance(set_slot.binding, IdentityBindingSet)
    assert set_slot.binding.refs == ["DAC/Healtheducation", "DAC/Medicaleducationtraining"]
    _assert_served_document_reproduces_spec_id(spec_id, base_identity)


def test_served_facet_set_reproduces_spec_id() -> None:
    common = [_value_slot("what", "SomeProp", "SomeValue")]
    spec_id, base_identity = build_spec_identity(
        shape_for("shape"),
        common,
        identity_version="spec1",
        explicit_facets={
            "measurementMethod": IdentityBindingSet(refs=["OECD_Estimate", "IMF_Estimate"])
        },
        open_roles=(),
    )
    assert base_identity.facets is not None
    facet = base_identity.facets["measurementMethod"]
    assert isinstance(facet, IdentityBindingSet)
    assert facet.refs == ["IMF_Estimate", "OECD_Estimate"]
    _assert_served_document_reproduces_spec_id(spec_id, base_identity)


@pytest.mark.parametrize(
    ("axis", "binding", "vector_id"),
    [
        pytest.param(
            "measurementMethod",
            IdentityFacetValueAbsent(ref=None),
            "spec_8972b8b9a034b8fa6754042c2fc02317",
            id="facet-null-ref-measurement-method",
        ),
        pytest.param(
            "unit",
            IdentityFacetValueNationalCurrency(
                national_currency=IdentityCurrencyRole(role="observationAbout")
            ),
            "spec_962556674020696f181fe33c86dbdf82",
            id="facet-national-currency",
        ),
    ],
)
def test_a_facet_value_pin_mints_its_own_id_matching_the_spec_kit_vector(
    axis: str, binding: IdentityFacetBinding, vector_id: str
) -> None:
    """A null measurementMethod ref and a national-currency unit are pins, not unbound axes, so the
    id differs from the unpinned identity's.
    """
    shape = {"kind": "statvar_schema", "measured_property": "developmentFinanceFlow"}
    slots = [_value_slot("how", "DevelopmentFinancePurpose", "Malaria")]
    entities = [_directional_entity("country/FRA", "origin")]

    spec_id, base_identity = build_spec_identity(
        shape,
        slots,
        identity_version="spec1",
        entities=entities,
        explicit_facets={axis: binding},
        open_roles=(),
    )
    unpinned_id, _ = build_spec_identity(
        shape, slots, identity_version="spec1", entities=entities, open_roles=()
    )

    assert spec_id == vector_id
    assert spec_id != unpinned_id
    assert base_identity.facets == {axis: binding}
    assert bound_facet_axes(slots, {axis: binding}) == {axis}
    _assert_served_document_reproduces_spec_id(spec_id, base_identity)


def test_served_duplicate_set_members_reproduce_spec_id() -> None:
    common = [_value_slot("what", "SomeProp", "SomeValue")]
    slots = [*common, _set_slot("source", None, ["OECD_DAC1", "OECD_DAC2A", "OECD_DAC1"])]
    spec_id, base_identity = build_spec_identity(
        shape_for("shape"), slots, identity_version="spec1", open_roles=()
    )
    assert base_identity.facets is not None
    provenance = base_identity.facets["provenance"]
    assert isinstance(provenance, IdentityBindingSet)
    assert provenance.refs == ["OECD_DAC1", "OECD_DAC2A"]
    _assert_served_document_reproduces_spec_id(spec_id, base_identity)


def test_served_singleton_set_collapses_and_reproduces_spec_id() -> None:
    common = [_value_slot("what", "SomeProp", "SomeValue")]
    slots = [*common, _set_slot("source", None, ["OECD_DAC1", "OECD_DAC1"])]
    spec_id, base_identity = build_spec_identity(
        shape_for("shape"), slots, identity_version="spec1", open_roles=()
    )
    assert base_identity.facets is not None
    provenance = base_identity.facets["provenance"]
    assert isinstance(provenance, IdentityBindingValue)
    assert provenance.ref == "OECD_DAC1"
    _assert_served_document_reproduces_spec_id(spec_id, base_identity)


def test_set_binding_order_independent() -> None:
    set_ab = _set_slot(
        "how", "DevelopmentFinancePurpose", ["DAC/Healtheducation", "DAC/Medicaleducationtraining"]
    )
    set_ba = _set_slot(
        "how", "DevelopmentFinancePurpose", ["DAC/Medicaleducationtraining", "DAC/Healtheducation"]
    )
    id_ab = compute_spec_id(
        shape_for("directional_roles"), [set_ab], identity_version="spec1", open_roles=()
    )
    id_ba = compute_spec_id(
        shape_for("directional_roles"), [set_ba], identity_version="spec1", open_roles=()
    )
    assert id_ab == id_ba


def test_different_shape_ids_produce_different_spec_ids() -> None:
    slots = [_value_slot("what", "SomeProp", "SomeValue")]
    id_a = compute_spec_id(shape_for("shape_a"), slots, identity_version="spec1", open_roles=())
    id_b = compute_spec_id(shape_for("shape_b"), slots, identity_version="spec1", open_roles=())
    assert id_a != id_b


def test_mint_identity_matches_build_spec_identity_for_the_equivalent_slots() -> None:
    slots = [
        _value_slot("what", "AFirstProp", "ValA"),
        _set_slot(
            "how",
            "DevelopmentFinancePurpose",
            ["DAC/Healtheducation", "DAC/Medicaleducationtraining"],
        ),
    ]
    expected_spec_id, expected_definition = build_spec_identity(
        shape_for("shape"), slots, identity_version="spec1", open_roles=()
    )

    projection = build_identity_projection(
        shape_for("shape"), slots, identity_version="spec1", open_roles=()
    )
    spec_id, definition = mint_identity(projection)

    assert spec_id == expected_spec_id
    assert definition == expected_definition


def test_unbound_and_absent_converge() -> None:
    base = [_value_slot("how", "DevelopmentFinancePurpose", "DAC/Health")]
    unbound_id = compute_spec_id(
        shape_for("directional_roles"),
        [*base, _unbound_slot("what", "DevelopmentFinanceScheme")],
        identity_version="spec1",
        open_roles=(),
    )
    absent_id = compute_spec_id(
        shape_for("directional_roles"),
        [*base, _absent_slot("what", "DevelopmentFinanceScheme")],
        identity_version="spec1",
        open_roles=(),
    )
    assert unbound_id == absent_id


def test_unbound_sentinel_stable_across_other_changes() -> None:
    id_a = compute_spec_id(
        shape_for("directional_roles"),
        [
            _value_slot("how", "DevelopmentFinancePurpose", "DAC/Health"),
            _unbound_slot("what", "DevelopmentFinanceScheme"),
        ],
        identity_version="spec1",
        open_roles=(),
    )
    id_b = compute_spec_id(
        shape_for("directional_roles"),
        [
            _value_slot("how", "DevelopmentFinancePurpose", "DAC/Malariacontrol"),
            _unbound_slot("what", "DevelopmentFinanceScheme"),
        ],
        identity_version="spec1",
        open_roles=(),
    )
    assert id_a != id_b


class TestWhereSlotNeverAffectsIdentity:
    def test_property_backed_where_slot_binding_ignored_when_entities_equal(self) -> None:
        common = [_value_slot("what", "DevelopmentFinanceScheme", "ODAGrants")]
        entities = [
            _directional_entity("country/ETH", "destination", "DevelopmentFinanceRecipient")
        ]
        id_a = compute_spec_id(
            shape_for("directional_roles"),
            [*common, _value_slot("where", "DevelopmentFinanceRecipient", "country/ETH")],
            identity_version="spec1",
            entities=entities,
            open_roles=(),
        )
        id_b = compute_spec_id(
            shape_for("directional_roles"),
            [*common, _value_slot("where", "DevelopmentFinanceRecipient", "country/KEN")],
            identity_version="spec1",
            entities=entities,
            open_roles=(),
        )
        assert id_a == id_b

    def test_property_less_where_slot_binding_ignored(self) -> None:
        entities = [_subject_entity("country/IND")]
        slots_no_where = [_value_slot("how", "activitySource", "GrossDomesticProduction")]
        slots_with_where = [
            *slots_no_where,
            Slot(
                key=SlotKey(axis="where", property=None, label="place"),
                binding=BindingValue(
                    value=SlotValue(
                        ref=GraphRef(ref="country/IND", label="India"), value_kind="entity"
                    )
                ),
            ),
        ]
        id_a = compute_spec_id(
            shape_for("shape"),
            slots_no_where,
            identity_version="spec1",
            entities=entities,
            open_roles=(),
        )
        id_b = compute_spec_id(
            shape_for("shape"),
            slots_with_where,
            identity_version="spec1",
            entities=entities,
            open_roles=(),
        )
        assert id_a == id_b

    def test_different_recipients_are_distinguished_via_entities_only(self) -> None:
        slots = [
            _value_slot("what", "DevelopmentFinanceScheme", "ODAGrants"),
            _value_slot("how", "DevelopmentFinancePurpose", "DAC/Health"),
        ]
        id_eth = compute_spec_id(
            shape_for("directional_roles"),
            slots,
            identity_version="spec1",
            entities=[
                _directional_entity("country/ETH", "destination", "DevelopmentFinanceRecipient")
            ],
            open_roles=(),
        )
        id_ken = compute_spec_id(
            shape_for("directional_roles"),
            slots,
            identity_version="spec1",
            entities=[
                _directional_entity("country/KEN", "destination", "DevelopmentFinanceRecipient")
            ],
            open_roles=(),
        )
        assert id_eth != id_ken


class TestWhenSlotNeverAffectsIdentity:
    def test_when_slot_binding_ignored_regardless_of_value(self) -> None:
        slots_a = [_when_slot_value(2010, 2020)]
        slots_b = [_when_slot_value(2015, 2018)]
        assert compute_spec_id(
            shape_for("shape"), slots_a, identity_version="spec1", open_roles=()
        ) == compute_spec_id(shape_for("shape"), slots_b, identity_version="spec1", open_roles=())

    def test_when_slot_present_vs_absent_from_the_list_agrees(self) -> None:
        other = _value_slot("what", "SomeProp", "SomeValue")
        id_without = compute_spec_id(
            shape_for("shape"), [other], identity_version="spec1", open_roles=()
        )
        id_with = compute_spec_id(
            shape_for("shape"),
            [other, _when_slot_value(2015, 2018)],
            identity_version="spec1",
            open_roles=(),
        )
        assert id_without == id_with


class TestSourceSlotMapsToProvenanceFacet:
    @pytest.mark.parametrize(
        ("source_a", "source_b"),
        [
            pytest.param(
                _unbound_slot("source", None),
                _value_slot("source", None, "OECD_DAC2A"),
                id="bound-vs-unbound",
            ),
            pytest.param(
                _value_slot("source", None, "OECD_DAC2A"),
                _value_slot("source", None, "OECD_DAC1"),
                id="different-bound-sources",
            ),
        ],
    )
    def test_bound_source_forms_produce_distinct_ids(self, source_a: Slot, source_b: Slot) -> None:
        common = [_value_slot("what", "SomeProp", "SomeValue")]
        assert compute_spec_id(
            shape_for("shape"), [*common, source_a], identity_version="spec1", open_roles=()
        ) != compute_spec_id(
            shape_for("shape"), [*common, source_b], identity_version="spec1", open_roles=()
        )

    @pytest.mark.parametrize(
        ("slots_a", "slots_b"),
        [
            pytest.param(
                [_unbound_slot("source", None)],
                [_absent_slot("source", None)],
                id="explicit-absent-vs-unbound",
            ),
            pytest.param([], [_unbound_slot("source", None)], id="omitted-vs-unbound"),
        ],
    )
    def test_omitted_source_forms_converge(self, slots_a: list[Slot], slots_b: list[Slot]) -> None:
        common = [_value_slot("what", "SomeProp", "SomeValue")]
        assert compute_spec_id(
            shape_for("shape"), [*common, *slots_a], identity_version="spec1", open_roles=()
        ) == compute_spec_id(
            shape_for("shape"), [*common, *slots_b], identity_version="spec1", open_roles=()
        )

    def test_source_set_binding_order_independent(self) -> None:
        common = [_value_slot("what", "SomeProp", "SomeValue")]
        id_ab = compute_spec_id(
            shape_for("shape"),
            [*common, _set_slot("source", None, ["OECD_DAC1", "OECD_DAC2A"])],
            identity_version="spec1",
            open_roles=(),
        )
        id_ba = compute_spec_id(
            shape_for("shape"),
            [*common, _set_slot("source", None, ["OECD_DAC2A", "OECD_DAC1"])],
            identity_version="spec1",
            open_roles=(),
        )
        assert id_ab == id_ba

    def test_duplicate_source_axis_slots_raise(self) -> None:
        common = [_value_slot("what", "SomeProp", "SomeValue")]
        slots = [
            *common,
            _value_slot("source", None, "OECD_DAC1"),
            _value_slot("source", None, "OECD_DAC2A"),
        ]
        with pytest.raises(ValueError, match="at most one source-axis slot"):
            compute_spec_id(shape_for("shape"), slots, identity_version="spec1", open_roles=())


class TestExplicitFacetBindings:
    def test_measurement_method_ref_binding_changes_id(self) -> None:
        common = [_value_slot("what", "SomeProp", "SomeValue")]
        id_unbound = compute_spec_id(
            shape_for("shape"), common, identity_version="spec1", open_roles=()
        )
        id_bound = compute_spec_id(
            shape_for("shape"),
            common,
            identity_version="spec1",
            explicit_facets={"measurementMethod": IdentityBindingValue(ref="GrossDisbursement")},
            open_roles=(),
        )
        assert id_unbound != id_bound

    def test_unit_ref_binding_changes_id(self) -> None:
        common = [_value_slot("what", "SomeProp", "SomeValue")]
        id_unbound = compute_spec_id(
            shape_for("shape"), common, identity_version="spec1", open_roles=()
        )
        id_bound = compute_spec_id(
            shape_for("shape"),
            common,
            identity_version="spec1",
            explicit_facets={"unit": IdentityBindingValue(ref="USD")},
            open_roles=(),
        )
        assert id_unbound != id_bound

    def test_unit_request_form_binding_changes_id(self) -> None:
        common = [_value_slot("what", "SomeProp", "SomeValue")]
        id_unbound = compute_spec_id(
            shape_for("shape"), common, identity_version="spec1", open_roles=()
        )
        id_bound = compute_spec_id(
            shape_for("shape"),
            common,
            identity_version="spec1",
            explicit_facets={
                "unit": IdentityFacetValueRequest(
                    request=IdentityUnitRequest(currency="USD", prices="current")
                )
            },
            open_roles=(),
        )
        assert id_unbound != id_bound

    def test_provenance_key_in_explicit_facets_is_ignored(self) -> None:
        common = [_value_slot("what", "SomeProp", "SomeValue")]
        id_no_explicit = compute_spec_id(
            shape_for("shape"), common, identity_version="spec1", open_roles=()
        )
        id_with_ignored_provenance = compute_spec_id(
            shape_for("shape"),
            common,
            identity_version="spec1",
            explicit_facets={"provenance": IdentityBindingValue(ref="OECD_DAC1")},
            open_roles=(),
        )
        assert id_no_explicit == id_with_ignored_provenance

    def test_measurement_method_and_source_slot_provenance_both_apply(self) -> None:
        common = [_value_slot("what", "SomeProp", "SomeValue")]
        slots_with_source = [*common, _value_slot("source", None, "OECD_DAC1")]
        id_source_only = compute_spec_id(
            shape_for("shape"), slots_with_source, identity_version="spec1", open_roles=()
        )
        id_both = compute_spec_id(
            shape_for("shape"),
            slots_with_source,
            identity_version="spec1",
            explicit_facets={"measurementMethod": IdentityBindingValue(ref="GrossDisbursement")},
            open_roles=(),
        )
        assert id_source_only != id_both

    def test_bound_facet_axes_reports_explicit_axes(self) -> None:
        common = [_value_slot("what", "SomeProp", "SomeValue")]
        slots_with_source = [*common, _value_slot("source", None, "OECD_DAC1")]
        axes = bound_facet_axes(
            slots_with_source,
            {
                "measurementMethod": IdentityBindingValue(ref="GrossDisbursement"),
                "unit": IdentityBindingValue(ref="USD"),
            },
        )
        assert axes == frozenset({"provenance", "measurementMethod", "unit"})

    def test_bound_facet_axes_defaults_to_slot_only_derivation(self) -> None:
        common = [_value_slot("what", "SomeProp", "SomeValue")]
        slots_with_source = [*common, _value_slot("source", None, "OECD_DAC1")]
        assert bound_facet_axes(slots_with_source) == frozenset({"provenance"})

    def test_measurement_method_and_unit_round_trip_through_identity_core(self) -> None:
        common = [_value_slot("what", "SomeProp", "SomeValue")]
        spec_id, base_identity = build_spec_identity(
            shape_for("shape"),
            common,
            identity_version="spec1",
            explicit_facets={
                "measurementMethod": IdentityBindingValue(ref="GrossDisbursement"),
                "unit": IdentityBindingValue(ref="USD"),
            },
            open_roles=(),
        )
        assert base_identity.facets is not None
        assert base_identity.facets["measurementMethod"] == IdentityBindingValue(
            ref="GrossDisbursement"
        )
        assert base_identity.facets["unit"] == IdentityBindingValue(ref="USD")
        rehashed = _identity_core.spec_id_from_value(base_identity.model_dump(exclude_none=True))
        assert rehashed == spec_id
        spec_id_again, _ = build_spec_identity(
            shape_for("shape"),
            common,
            identity_version="spec1",
            explicit_facets={
                "measurementMethod": IdentityBindingValue(ref="GrossDisbursement"),
                "unit": IdentityBindingValue(ref="USD"),
            },
            open_roles=(),
        )
        assert spec_id_again == spec_id

    def test_unbound_slot_is_identity_bearing(self) -> None:
        slots = [
            _value_slot("what", "BoundProp", "BoundValue"),
            _unbound_slot("how", "UnboundProp"),
        ]
        spec_id, base_identity = build_spec_identity(
            shape_for("shape"), slots, identity_version="spec1", open_roles=()
        )
        assert any(s.binding.state == "unbound" for s in base_identity.slots)
        rehashed = _identity_core.spec_id_from_value(base_identity.model_dump(exclude_none=True))
        assert rehashed == spec_id

        spec_id_without_unbound, _ = build_spec_identity(
            shape_for("shape"),
            [_value_slot("what", "BoundProp", "BoundValue")],
            identity_version="spec1",
            open_roles=(),
        )
        assert spec_id_without_unbound != spec_id


class TestFailLoudOnMalformedInput:
    def test_binding_value_with_no_ref_raises(self) -> None:
        literal_slot = Slot(
            key=_slot_key("what", "SomeProp"),
            binding=BindingValue(value=SlotValue(ref=None, value_kind="literal", literal="foo")),
        )
        with pytest.raises(ValueError, match="no ref"):
            compute_spec_id(
                shape_for("shape"), [literal_slot], identity_version="spec1", open_roles=()
            )

    def test_binding_set_member_with_no_ref_raises(self) -> None:
        set_slot = Slot(
            key=_slot_key("how", "SomeProp"),
            binding=BindingSet(
                values=[
                    SlotValue(ref=GraphRef(ref="a", label="a"), value_kind="enum_value"),
                    SlotValue(ref=None, value_kind="literal", literal="b"),
                ]
            ),
        )
        with pytest.raises(ValueError, match="no ref"):
            compute_spec_id(shape_for("shape"), [set_slot], identity_version="spec1", open_roles=())

    def test_what_slot_with_no_property_raises(self) -> None:
        no_prop_slot = Slot(key=_slot_key("what", None, "label"), binding=BindingUnbound())
        with pytest.raises(ValueError, match="no constraint property"):
            compute_spec_id(
                shape_for("shape"), [no_prop_slot], identity_version="spec1", open_roles=()
            )

    def test_unknown_binding_type_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown binding type"):
            slot_binding_member(object())


def test_entities_absent_none_and_empty_list_all_agree() -> None:
    slots = [_value_slot("what", "SomeProp", "SomeValue")]
    assert compute_spec_id(
        shape_for("shape"), slots, identity_version="spec1", open_roles=()
    ) == compute_spec_id(
        shape_for("shape"), slots, identity_version="spec1", entities=None, open_roles=()
    )
    assert compute_spec_id(
        shape_for("shape"), slots, identity_version="spec1", open_roles=()
    ) == compute_spec_id(
        shape_for("shape"), slots, identity_version="spec1", entities=[], open_roles=()
    )


def test_entities_same_role_bucket_order_independent() -> None:
    slots = [_value_slot("what", "DevelopmentFinanceScheme", "ODAGrants")]
    e1 = _directional_entity("country/ETH", "destination", "DevelopmentFinanceRecipient")
    e2 = _directional_entity("country/KEN", "destination", "DevelopmentFinanceRecipient")
    id_ab = compute_spec_id(
        shape_for("directional_roles"),
        slots,
        identity_version="spec1",
        entities=[e1, e2],
        open_roles=(),
    )
    id_ba = compute_spec_id(
        shape_for("directional_roles"),
        slots,
        identity_version="spec1",
        entities=[e2, e1],
        open_roles=(),
    )
    assert id_ab == id_ba


@pytest.mark.parametrize(
    ("shape_name", "slots", "entities_a", "entities_b"),
    [
        pytest.param(
            "economicactivity_amount_measuredvalue_nominal",
            [_value_slot("how", "activitySource", "GrossDomesticProduction")],
            [_subject_entity("country/IND")],
            [_subject_entity("country/BRA")],
            id="different-subject-entities",
        ),
        pytest.param(
            "directional_roles",
            [],
            [_directional_entity("country/USA", "origin")],
            [_directional_entity("country/USA", "destination")],
            id="origin-vs-destination",
        ),
        pytest.param(
            "shape",
            [],
            [_subject_entity("country/USA")],
            [_directional_entity("country/USA", "origin")],
            id="subject-vs-origin",
        ),
    ],
)
def test_entity_role_buckets_remain_distinct(
    shape_name: str,
    slots: list[Slot],
    entities_a: list[Entity],
    entities_b: list[Entity],
) -> None:
    assert compute_spec_id(
        shape_for(shape_name), slots, identity_version="spec1", entities=entities_a, open_roles=()
    ) != compute_spec_id(
        shape_for(shape_name), slots, identity_version="spec1", entities=entities_b, open_roles=()
    )


def test_directional_role_dcid_does_not_affect_identity() -> None:
    slots: list[Slot] = []
    id_a = compute_spec_id(
        shape_for("directional_roles"),
        slots,
        identity_version="spec1",
        entities=[
            _directional_entity(
                "country/ETH", "destination", role_dcid="DevelopmentFinanceRecipient"
            ),
        ],
        open_roles=(),
    )
    id_b = compute_spec_id(
        shape_for("directional_roles"),
        slots,
        identity_version="spec1",
        entities=[_directional_entity("country/ETH", "destination", role_dcid="someOtherProperty")],
        open_roles=(),
    )
    assert id_a == id_b


class TestRequestedWindow:
    _SLOTS: ClassVar[list[Slot]] = [_value_slot("what", "SomeProp", "SomeValue")]

    def test_none_maps_to_all_distinct_from_latest(self) -> None:
        id_none = compute_spec_id(
            shape_for("shape"),
            self._SLOTS,
            identity_version="spec1",
            requested_window=None,
            open_roles=(),
        )
        id_latest = compute_spec_id(
            shape_for("shape"),
            self._SLOTS,
            identity_version="spec1",
            requested_window="latest",
            open_roles=(),
        )
        assert id_none != id_latest

    @pytest.mark.parametrize(
        ("window_a", "window_b"),
        [
            pytest.param(None, TimeWindow(start_year=2015, end_year=2020), id="all-vs-range"),
            pytest.param(
                "latest", TimeWindow(start_year=2015, end_year=2020), id="latest-vs-range"
            ),
            pytest.param(
                TimeWindow(start_year=2015, end_year=2020),
                TimeWindow(end_year=2020),
                id="full-range-vs-open-start",
            ),
            pytest.param(
                TimeWindow(start_year=2015, end_year=2020),
                TimeWindow(start_year=2015),
                id="full-range-vs-open-end",
            ),
            pytest.param(
                TimeWindow(end_year=2020),
                TimeWindow(start_year=2020),
                id="open-start-vs-open-end",
            ),
            pytest.param(
                TimeWindow(start_year=2010, end_year=2020),
                TimeWindow(start_year=2005, end_year=2020),
                id="different-bounds",
            ),
            pytest.param(
                TimeWindow(start_year=2010, end_year=2020),
                TimeWindow(start_year=2005, end_year=2020),
                id="when-slot-companion",
            ),
        ],
    )
    def test_window_shapes_remain_distinct(
        self,
        window_a: TimeWindow | str | None,
        window_b: TimeWindow | str | None,
    ) -> None:
        assert compute_spec_id(
            shape_for("shape"),
            self._SLOTS,
            identity_version="spec1",
            requested_window=window_a,
            open_roles=(),
        ) != compute_spec_id(
            shape_for("shape"),
            self._SLOTS,
            identity_version="spec1",
            requested_window=window_b,
            open_roles=(),
        )


def test_reversed_requested_window_raises_identity_error() -> None:
    """`TimeWindow` permits a reversed range, so identity validation catches it."""
    slots = [_value_slot("what", "SomeProp", "SomeValue")]
    with pytest.raises(IdentityError) as exc_info:
        compute_spec_id(
            shape_for("shape"),
            slots,
            identity_version="spec1",
            requested_window=TimeWindow(start_year=2020, end_year=2015),
            open_roles=(),
        )
    assert exc_info.value.category == "reversed_range"


def test_ids_agree_despite_differing_when_slot_binding() -> None:
    requested = TimeWindow(start_year=2010, end_year=2020)
    coverage = TimeWindow(start_year=2015, end_year=2018)
    entities = [_subject_entity("country/IND")]
    slots = [_value_slot("how", "activitySource", "GrossDomesticProduction")]

    asked_id = compute_spec_id(
        shape_for("shape"),
        [*slots, _when_slot_value(requested.start_year, requested.end_year)],
        identity_version="spec1",
        entities=entities,
        requested_window=requested,
        open_roles=(),
    )
    covered_id = compute_spec_id(
        shape_for("shape"),
        [*slots, _when_slot_value(coverage.start_year, coverage.end_year)],
        identity_version="spec1",
        entities=entities,
        requested_window=requested,
        open_roles=(),
    )
    assert asked_id == covered_id
