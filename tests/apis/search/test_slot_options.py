"""End-to-end tests for the slot option taxonomies returned with a resolved spec."""

from __future__ import annotations

import copy

import pytest

from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values import measure_election
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.doors.request import RawTextInput, ResolveRequest
from dfo_apis.search.models.doors.response import DefinitePart
from dfo_data_tools.indexes.code_index.model.five_tuples import row_five_tuple
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from search.engine.region.grounding import _ground_answer
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _resolve(query: str) -> DefinitePart:
    r = offline_resolve(
        ResolveRequest(input=RawTextInput(query=query)), sdmx=FakeSdmxClient()
    ).parts[0]
    assert isinstance(r, DefinitePart)
    return r


def test_slot_options_key_matches_a_bound_slot():
    """Every SlotOptions.key corresponds to a real Slot in spec.resolved.slots
    (axis + property.dcid), so a client can always resolve the binding a set
    of options belongs to."""
    r = _resolve("fertility rate in Kenya")
    spec = r.spec
    slot_keys = {
        (s.key.axis, s.key.property.ref if s.key.property else None) for s in spec.resolved.slots
    }
    for so in spec.resolved.slot_options:
        key = (so.key.axis, so.key.property.ref if so.key.property else None)
        assert key in slot_keys


def test_no_taxonomy_yields_no_slot_options():
    """A shape with no constraint slots returns an empty options list.

    The direct _ground_answer call avoids live taxonomy discovery.
    """
    shape_draft = ShapeDraft(
        shape_id="person_count_measuredvalue",
        label="Total population",
        pop_type_dcid="Person",
        meas_prop_dcid="count",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(),
    )
    # slot_options is tuple index 7. inapplicable_slots and warnings follow at 8 and 9.
    result = _ground_answer(
        shape_draft,
        bindings=[],
        sv_dcids=["Count_Person"],
        roles={},
        graph=FakeGraph(),
        open_axes=frozenset(),
    )
    slot_options = result[7]
    assert slot_options == []


class _LabelBatches(FakeGraph):
    """A graph that records the ids of each label batch."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.batches: list[frozenset[str]] = []

    def node_labels_batch(self, dcids):
        self.batches.append(frozenset(dcids))
        return super().node_labels_batch(dcids)


@pytest.mark.parametrize(
    ("labelled", "bound", "offered", "truncated"),
    [
        pytest.param(("A", "B", "C"), False, ["A", "B", "C"], False, id="open"),
        pytest.param(("A", "B"), False, ["A", "B"], True, id="open-without-a-label"),
        pytest.param(("A", "B", "C"), True, ["A"], True, id="bound"),
    ],
)
def test_an_open_slot_of_a_listed_flow_family_offers_every_value_it_takes(
    monkeypatch, labelled, bound, offered, truncated
):
    """Recall gives one variable of a flow family whose three the code index lists. An open
    slot offers all three values, named in the one label batch grounding reads, and is
    truncated only where one has no label. A bound slot keeps the recalled value."""
    rows = tuple(
        StatVarRow(
            dcid=f"TESTFIXTURE/debt/{value}",
            population_type="FinancialFlow",
            measured_property="amount",
            stat_type="measuredValue",
            measurement_qualifier="Nominal",
            measurement_denominator=None,
            observation_properties=("financingRecipient",),
            constraint_properties={"debtorType": value},
            datasets=("provenance/Test",),
        )
        for value in ("A", "B", "C")
    )
    index = copy.copy(get_index())
    index.listed_statvars = rows
    index.listed_by_five_tuple = {row_five_tuple(rows[0]): rows}
    monkeypatch.setattr(measure_election, "get_index", lambda: index)
    recalled = rows[0].dcid
    shape_draft = ShapeDraft(
        shape_id="debt",
        label="debt",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=(SlotKeyDraft(axis="how", property_dcid="debtorType", label="debtor type"),),
        sv_arc_facts={
            recalled: {
                "constraintProperties": {"nodes": [{"dcid": "debtorType"}]},
                "debtorType": {"nodes": [{"dcid": "A"}]},
                "measurementQualifier": {"nodes": [{"dcid": "Nominal"}]},
                "observationProperties": {"nodes": [{"dcid": "financingRecipient"}]},
            }
        },
        slot_taxonomy={"how:debtorType": ["A"]},
        declared_roles=("financingRecipient",),
    )
    graph = _LabelBatches(nodes={value: {"label": f"Debtor {value}"} for value in labelled})

    [menu] = _ground_answer(
        shape_draft,
        bindings=[
            SlotBindingDraft(
                axis="how", property_dcid="debtorType", kind="value", value_dcids=["A"]
            )
        ]
        if bound
        else [],
        sv_dcids=[recalled],
        roles={},
        graph=graph,
        open_axes=frozenset(),
    )[7]

    assert [option.value.ref.ref for option in menu.options] == offered
    assert menu.truncated is truncated
    assert len(graph.batches) == 1


def test_total_population_india_now_has_residence_classification_taxonomy():
    """Count_Person exposes its Rural and Urban residence options."""
    r = _resolve("total population India")
    spec = r.spec
    assert [sv.ref.ref for sv in spec.resolved.members] == ["Count_Person"]
    by_prop = {so.key.property.ref: so for so in spec.resolved.slot_options if so.key.property}
    residence_opts = by_prop["placeOfResidenceClassification"]
    assert residence_opts.key.axis == "how"
    assert residence_opts.source == "observed"
    assert residence_opts.truncated is True
    observed = {o.value.ref.ref for o in residence_opts.options}
    assert observed and observed <= {"Urban", "Rural"}, (
        f"expected residence siblings drawn from Urban/Rural, got {observed}"
    )


def test_spec_id_stable_regardless_of_slot_options():
    """Recomputing slot options leaves the spec id unchanged."""
    r1 = _resolve("fertility rate in Kenya")
    r2 = _resolve("fertility rate in Kenya")
    assert r1.spec.spec_id == r2.spec.spec_id
    assert r1.spec.resolved.slot_options  # sanity: options were actually computed
