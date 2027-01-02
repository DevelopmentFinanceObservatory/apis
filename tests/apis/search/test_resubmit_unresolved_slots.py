"""Unresolved constraint arcs are distinct from absent arcs."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.terms.grammar import BindingUnbound, Slot, SlotKey
from search.engine.region.arcs import (
    inapplicable_slots_from_arcs,
    unresolved_slots_from_arcs,
)
from tests.apis.search.support._builders import unbound_slot as _unbound_slot
from tests.apis.search.support._builders import value_slot as _value_slot

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_UNRESOLVED_NODE = {"nodes": [{"types": ["ProvisionalNode"], "provenanceId": "dc/base/Schema"}]}


def _arcs_with_unresolved_gender() -> dict:
    return {
        "constraintProperties": {"nodes": [{"dcid": "gender"}]},
        "gender": _UNRESOLVED_NODE,
    }


class TestMechanismDirect:
    def test_present_but_unresolved_property_is_reported(self):
        slots = [_unbound_slot("how", "gender", "gender")]
        result = unresolved_slots_from_arcs(
            slots=slots,
            sv_dcids=["sv_unresolved"],
            arcs_by_sv={"sv_unresolved": _arcs_with_unresolved_gender()},
        )
        assert result == ["gender"]

    def test_resolved_property_is_not_reported(self):
        slots = [_unbound_slot("how", "gender", "gender")]
        arcs = {
            "constraintProperties": {"nodes": [{"dcid": "gender"}]},
            "gender": {"nodes": [{"dcid": "Female"}]},
        }
        result = unresolved_slots_from_arcs(
            slots=slots, sv_dcids=["sv_resolved"], arcs_by_sv={"sv_resolved": arcs}
        )
        assert result == []

    def test_genuinely_absent_property_is_not_reported(self):
        slots = [_unbound_slot("how", "gender", "gender")]
        arcs = {"constraintProperties": {"nodes": [{"dcid": "gender"}]}}
        result = unresolved_slots_from_arcs(
            slots=slots, sv_dcids=["sv_absent"], arcs_by_sv={"sv_absent": arcs}
        )
        assert result == []

    def test_bound_slot_never_reported_even_if_unresolved(self):
        slots = [_value_slot("how", "gender", "gender", "Female")]
        result = unresolved_slots_from_arcs(
            slots=slots,
            sv_dcids=["sv_unresolved"],
            arcs_by_sv={"sv_unresolved": _arcs_with_unresolved_gender()},
        )
        assert result == []

    def test_where_when_source_axes_never_candidates(self):
        slots = [
            _value_slot("where", "someProp", "place", "country/IND"),
            Slot(
                key=SlotKey(axis="when", property=None, label="time window"),
                binding=BindingUnbound(),
            ),
        ]
        result = unresolved_slots_from_arcs(
            slots=slots,
            sv_dcids=["sv_unresolved"],
            arcs_by_sv={"sv_unresolved": _arcs_with_unresolved_gender()},
        )
        assert result == []

    def test_sv_missing_from_arcs_map_contributes_nothing(self):
        slots = [_unbound_slot("how", "gender", "gender")]
        result = unresolved_slots_from_arcs(
            slots=slots, sv_dcids=["SomeUnconfirmedSV"], arcs_by_sv={"SomeUnconfirmedSV": None}
        )
        assert result == []

    def test_disjoint_from_inapplicable_slots_from_arcs(self):
        slots = [_unbound_slot("how", "gender", "gender")]
        arcs_by_sv = {"sv_unresolved": _arcs_with_unresolved_gender()}
        inapplicable = inapplicable_slots_from_arcs(
            slots=slots, sv_dcids=list(arcs_by_sv), arcs_by_sv=arcs_by_sv
        )
        unresolved = unresolved_slots_from_arcs(
            slots=slots, sv_dcids=list(arcs_by_sv), arcs_by_sv=arcs_by_sv
        )
        assert inapplicable == []
        assert unresolved == ["gender"]
