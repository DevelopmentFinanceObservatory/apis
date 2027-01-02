"""Applicability is recomputed from confirmed `StatVar` arcs: an unbound binding cannot tell a
widened slot from an inapplicable one.

Only `TestMechanismDirect` yields a non-empty `inapplicable_slots`. The resubmit fixtures declare no
axis their members lack, so they prove the wiring and an empty result.
"""

from __future__ import annotations

import pytest

from dfo_apis.search.models.spec.spec_id import compute_spec_id
from dfo_apis.search.models.terms.entity import (
    Entity,
    EntityRoleSubject,
)
from dfo_apis.search.models.terms.grammar import (
    BindingUnbound,
    GraphRef,
    Slot,
    SlotKey,
)
from search.engine.region.arcs import inapplicable_slots_from_arcs
from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from tests.apis.search.support._base_identity import (
    GDP_SHAPE,
    PERSON_COUNT_SHAPE,
    make_base,
    make_identity,
    subject_entity,
)
from tests.apis.search.support._builders import unbound_slot as _unbound_slot
from tests.apis.search.support._builders import value_slot as _value_slot
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import walk_options
from tests.apis.search.test_resubmit_standard_widen import (
    ACTIVITY_SOURCE_UNBOUND,
    GDP_ENTITY_DCID,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


class TestMechanismDirect:
    def test_three_genuinely_undeclared_properties_are_reported(self):
        """`Count_Person` has no `constraintProperties`, and the bound place and when/source axes
        are excluded.
        """
        graph = FakeGraph()
        count_person_arcs = graph.node_arcs("Count_Person")
        assert count_person_arcs is not None
        assert "constraintProperties" not in count_person_arcs, (
            "fixture drift: Count_Person is expected to carry no constraint arcs "
            "at all, which is what makes it the reported regression's own case"
        )

        slots = [
            _unbound_slot("how", "gender", "gender"),
            _unbound_slot("how", "placeOfResidenceClassification", "place of residence"),
            _unbound_slot("how", "age", "age"),
            _value_slot("where", "someProp", "place", "country/IND"),
            Slot(
                key=SlotKey(axis="when", property=None, label="time window"),
                binding=BindingUnbound(),
            ),
        ]
        result = inapplicable_slots_from_arcs(
            slots=slots,
            sv_dcids=["Count_Person"],
            arcs_by_sv={"Count_Person": count_person_arcs},
        )
        assert set(result) == {"gender", "placeOfResidenceClassification", "age"}
        assert len(result) == 3

    def test_property_asserted_by_any_resolved_sv_is_not_reported(self):
        graph = FakeGraph()
        arcs_by_sv = {
            "Count_Person": graph.node_arcs("Count_Person"),
            "Count_Person_Female": graph.node_arcs("Count_Person_Female"),
        }
        slots = [_unbound_slot("how", "gender", "gender")]
        result = inapplicable_slots_from_arcs(
            slots=slots, sv_dcids=list(arcs_by_sv), arcs_by_sv=arcs_by_sv
        )
        assert result == []

    def test_bound_slot_never_reported_even_if_arcs_lack_it(self):
        slots = [_value_slot("how", "gender", "gender", "Female")]
        result = inapplicable_slots_from_arcs(
            slots=slots,
            sv_dcids=["Count_Person"],
            arcs_by_sv={"Count_Person": {}},  # no constraint arcs at all
        )
        assert result == []

    def test_where_when_source_axes_never_candidates(self):
        slots = [
            _value_slot("where", "someProp", "place", "country/IND"),
            Slot(
                key=SlotKey(axis="when", property=None, label="time window"),
                binding=BindingUnbound(),
            ),
            Slot(
                key=SlotKey(axis="source", property=None, label="data source"),
                binding=BindingUnbound(),
            ),
        ]
        result = inapplicable_slots_from_arcs(
            slots=slots, sv_dcids=["Count_Person"], arcs_by_sv={"Count_Person": {}}
        )
        assert result == []

    def test_sv_missing_from_arcs_map_contributes_nothing(self):
        slots = [_unbound_slot("how", "gender", "gender")]
        result = inapplicable_slots_from_arcs(
            slots=slots, sv_dcids=["SomeUnconfirmedSV"], arcs_by_sv={"SomeUnconfirmedSV": None}
        )
        assert result == ["gender"]


def _assert_never_bound_and_inapplicable(spec) -> None:
    bound_props = {
        s.key.property.ref
        for s in spec.resolved.slots
        if s.key.property is not None and s.binding.kind != "unbound"
    }
    assert not (set(spec.resolved.inapplicable_slots) & bound_props)


class TestEndToEndResubmit:
    def test_standard_promote_unchanged_count_person_stays_coherent(self):
        entities = [subject_entity("country/IND")]
        base_identity = make_identity(PERSON_COUNT_SHAPE, entities=entities)
        inp = DefinitionPayload(
            identity=base_identity,
        )
        region = resolve_definition(
            identity_version="spec1",
            inp=inp,
            graph=FakeGraph(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=walk_options(FakeGraph()),
        )
        assert region.status == "definite"
        spec = region.specs[0]
        assert spec.resolved.inapplicable_slots == []
        _assert_never_bound_and_inapplicable(spec)

    def test_standard_promote_widen_is_not_reported_inapplicable(self):
        entities = [subject_entity(GDP_ENTITY_DCID)]
        inp = DefinitionPayload(
            identity=make_base(GDP_SHAPE, slots=[ACTIVITY_SOURCE_UNBOUND], entities=entities)[1],
        )
        region = resolve_definition(
            identity_version="spec1",
            inp=inp,
            graph=FakeGraph(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=walk_options(FakeGraph()),
        )
        assert region.status == "definite"
        spec = region.specs[0]
        activity_slot = next(
            s
            for s in spec.resolved.slots
            if s.key.property is not None and s.key.property.ref == "activitySource"
        )
        assert activity_slot.binding.kind == "unbound"
        assert "activitySource" not in spec.resolved.inapplicable_slots
        _assert_never_bound_and_inapplicable(spec)


class TestHashNeutrality:
    def test_unchanged_standard_resubmit_spec_id_is_stable(self):
        entities = [subject_entity("country/IND")]
        base_identity = make_identity(PERSON_COUNT_SHAPE, entities=entities)
        inp = DefinitionPayload(
            identity=base_identity,
        )
        region_a = resolve_definition(
            identity_version="spec1",
            inp=inp,
            graph=FakeGraph(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=walk_options(FakeGraph()),
        )
        region_b = resolve_definition(
            identity_version="spec1",
            inp=inp,
            graph=FakeGraph(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=walk_options(FakeGraph()),
        )
        assert region_a.specs[0].spec_id == region_b.specs[0].spec_id
        assert region_a.specs[0].spec_id == "spec_f28a3b0c6d46c2ab8bb99edb1c14799f"

    def test_widened_resubmit_spec_id_unaffected_by_inapplicable_recompute(self):
        """`inapplicable_slots` is outside the identity projection, so recomputing it cannot move
        the `spec_id`.
        """
        entities = [subject_entity(GDP_ENTITY_DCID)]
        inp = DefinitionPayload(
            identity=make_base(GDP_SHAPE, slots=[ACTIVITY_SOURCE_UNBOUND], entities=entities)[1],
        )
        region = resolve_definition(
            identity_version="spec1",
            inp=inp,
            graph=FakeGraph(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=walk_options(FakeGraph()),
        )
        spec = region.specs[0]
        # `activitySource` is the only hashed slot, as unbound.
        reference_slots = [
            Slot(
                key=SlotKey(
                    axis="how",
                    property=GraphRef(ref="activitySource", label="activity source"),
                    label="activity source",
                ),
                binding=BindingUnbound(),
            )
        ]
        reference_entities = [
            Entity(
                ref=GraphRef(ref=GDP_ENTITY_DCID, label=GDP_ENTITY_DCID),
                entity_type=None,
                role=EntityRoleSubject(),
            )
        ]
        reference_id = compute_spec_id(
            GDP_SHAPE,
            reference_slots,
            identity_version="spec1",
            entities=reference_entities,
            open_roles=(),
        )
        assert spec.spec_id == reference_id
