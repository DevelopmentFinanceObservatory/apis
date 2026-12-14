"""End-to-end tests for the slot option taxonomies returned with a resolved spec."""

from __future__ import annotations

import pytest

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.models.doors.request import RawTextInput, ResolveRequest
from dfo_apis.search.models.doors.response import DefinitePart
from dfo_apis.search.resolve.grounding.ground import _ground_answer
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
