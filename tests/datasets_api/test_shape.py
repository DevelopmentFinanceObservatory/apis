"""Pins role defaults, constraint slots, and refusals."""

from __future__ import annotations

import pytest

from code_index.additivity import measure_is_count
from datasets_api.codes_materialise import MemberNotResolvable
from datasets_api.shape import resolve_shape
from dc_graph import GraphClient
from materialise.trace import ResolvedStatVar, stated_five_tuples

from ._graph_doubles import FakeMintGraphReader

# A StatVar declaring two roles via `observationProperties`, plus one bound
# constraint slot.
_BILATERAL_ODA_ARCS = {
    "typeOf": ("StatisticalVariable",),
    "observationProperties": ("provider", "recipient"),
    "measuredProperty": ("amount",),
    "populationType": ("DevelopmentFinance",),
    "constraintProperties": ("DevelopmentFinanceScheme",),
    "DevelopmentFinanceScheme": ("ODAGrants",),
}

# A single declared role, no constraint slots.
_RECIPIENT_ONLY_ARCS = {
    "typeOf": ("StatisticalVariable",),
    "observationProperties": ("recipient",),
    "measuredProperty": ("amount",),
    "populationType": ("DevelopmentFinance",),
}

# `observationProperties` itself names `observationAbout`.
_DEGENERATE_ARCS = {
    "typeOf": ("StatisticalVariable",),
    "observationProperties": ("observationAbout",),
    "measuredProperty": ("amount",),
    "populationType": ("DevelopmentFinance",),
}

# Modelled on the live-probed Count_Person/LifeExpectancy_Person shapes: no
# `observationProperties` arc at all, no `constraintProperties`.
_COUNT_PERSON_ARCS = {
    "typeOf": ("StatisticalVariable",),
    "measuredProperty": ("count",),
    "populationType": ("Person",),
}

# Modelled on the live-probed Count_Person_Female shape: a single bound
# constraint slot, no declared roles beyond the default.
_COUNT_PERSON_FEMALE_ARCS = {
    "typeOf": ("StatisticalVariable",),
    "measuredProperty": ("count",),
    "populationType": ("Person",),
    "constraintProperties": ("gender",),
    "gender": ("Female",),
}


def test_declares_roles_from_observation_properties_in_arc_order():
    graph = FakeMintGraphReader(arcs={"BilateralODAGrants": _BILATERAL_ODA_ARCS})

    shape = resolve_shape("dcid:BilateralODAGrants", graph=graph)

    assert shape.stat_var == "dcid:BilateralODAGrants"
    assert shape.declared_roles == ("provider", "recipient")
    assert shape.measured_property == "amount"
    assert shape.population_type == "DevelopmentFinance"
    assert shape.slots == (("DevelopmentFinanceScheme", "ODAGrants"),)


def test_declares_a_single_role_from_a_one_valued_observation_properties_arc():
    graph = FakeMintGraphReader(arcs={"RecipientOnly": _RECIPIENT_ONLY_ARCS})

    shape = resolve_shape("dcid:RecipientOnly", graph=graph)

    assert shape.declared_roles == ("recipient",)
    assert shape.slots == ()


def test_absent_observation_properties_arc_defaults_to_observation_about():
    graph = FakeMintGraphReader(arcs={"CountPerson": _COUNT_PERSON_ARCS})

    shape = resolve_shape("dcid:CountPerson", graph=graph)

    assert shape.declared_roles == ("observationAbout",)
    assert shape.measured_property == "count"
    assert shape.population_type == "Person"


def test_empty_observation_properties_arc_defaults_the_same_as_absent():
    # Absent and empty arcs both read as `()`.
    graph = FakeMintGraphReader(
        arcs={
            "CountPerson": {**_COUNT_PERSON_ARCS, "observationProperties": ()},
        }
    )

    shape = resolve_shape("dcid:CountPerson", graph=graph)

    assert shape.declared_roles == ("observationAbout",)


def test_resolves_constraint_slots_with_their_bound_values():
    graph = FakeMintGraphReader(arcs={"CountPersonFemale": _COUNT_PERSON_FEMALE_ARCS})

    shape = resolve_shape("dcid:CountPersonFemale", graph=graph)

    assert shape.declared_roles == ("observationAbout",)
    assert shape.slots == (("gender", "Female"),)


def test_a_constraint_property_the_statvar_leaves_unbound_is_none():
    graph = FakeMintGraphReader(
        arcs={
            "CountPersonFemale": {
                **_COUNT_PERSON_FEMALE_ARCS,
                "gender": (),  # constraintProperties names it, with no bound value
            }
        }
    )

    shape = resolve_shape("dcid:CountPersonFemale", graph=graph)

    assert shape.slots == (("gender", None),)


def test_a_multi_valued_constraint_arc_refuses_rather_than_pinning_either_value():
    # Multiple constraint values cannot identify one slot value.
    graph = FakeMintGraphReader(
        arcs={"CountPersonFemale": {**_COUNT_PERSON_FEMALE_ARCS, "gender": ("Female", "Male")}}
    )

    with pytest.raises(MemberNotResolvable) as excinfo:
        resolve_shape("dcid:CountPersonFemale", graph=graph)

    assert excinfo.value.members == ("dcid:CountPersonFemale",)
    assert "gender" in str(excinfo.value.__cause__)


def test_a_node_whose_typeof_omits_statisticalvariable_refuses():
    # The graph resolves this node as a `Class`.
    graph = FakeMintGraphReader(
        arcs={"DevelopmentFinance": {"typeOf": ("Class",), "name": ("Development Finance",)}}
    )

    with pytest.raises(MemberNotResolvable) as excinfo:
        resolve_shape("dcid:DevelopmentFinance", graph=graph)
    assert excinfo.value.members == ("dcid:DevelopmentFinance",)


def test_an_unheld_node_refuses_the_same_way_as_a_held_non_statvar():
    # An unheld dcid and a node with empty arcs both read as `()`, so they refuse identically.
    graph = FakeMintGraphReader(arcs={})

    with pytest.raises(MemberNotResolvable) as excinfo:
        resolve_shape("dcid:NotAKnownShape", graph=graph)
    assert excinfo.value.members == ("dcid:NotAKnownShape",)


def test_observation_about_declared_alongside_nothing_else_still_refuses():
    # The degenerate-role guard also rejects `observationAbout` as the only declared role.
    graph = FakeMintGraphReader(arcs={"Degenerate": _DEGENERATE_ARCS})

    with pytest.raises(MemberNotResolvable) as excinfo:
        resolve_shape("dcid:Degenerate", graph=graph)
    assert excinfo.value.members == ("dcid:Degenerate",)


def _count_person_post(denominator: list[dict[str, str]] | None):
    """A `/v2/node` answer for `Count_Person` as the graph serves it, with `denominator` as its
    `measurementDenominator` entries: `{}` is a target the graph cannot resolve, as
    `tests/materialise/test_parse_arcs.py` reads one."""

    def post(self, path, payload, *, deadline=None):
        arcs = {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "measuredProperty": {"nodes": [{"dcid": "count"}]},
            "populationType": {"nodes": [{"dcid": "Person"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
        }
        if denominator is not None:
            arcs["measurementDenominator"] = {"nodes": denominator}
        return {"data": {"Count_Person": {"arcs": arcs}}}

    return post


@pytest.mark.parametrize(
    ("denominator", "named", "unresolved", "count"),
    [
        pytest.param(None, None, False, True, id="none"),
        pytest.param([{}], None, True, False, id="unresolved"),
        pytest.param([{"dcid": "Count_Household"}], "Count_Household", False, False, id="named"),
    ],
)
def test_a_denominator_the_graph_cannot_resolve_reads_as_a_denominator_through_the_trace(
    monkeypatch: pytest.MonkeyPatch,
    denominator: list[dict[str, str]] | None,
    named: str | None,
    unresolved: bool,
    count: bool,
) -> None:
    """A `measurementDenominator` whose target the graph cannot resolve leaves the shape's
    `measurement_denominator` unnamed and states the denominator present, which the trace
    entry carries to the move facts, so the measure reads as no count."""
    monkeypatch.setattr(GraphClient, "post", _count_person_post(denominator))

    shape = resolve_shape("dcid:Count_Person", graph=GraphClient(base_url="http://fake/core/api"))
    entry = ResolvedStatVar(
        ref=shape.stat_var,
        roles=shape.declared_roles,
        observation_count=1,
        measured_property=shape.measured_property,
        stat_type=shape.stat_type,
        measurement_denominator=shape.measurement_denominator,
        denominator_unresolved=shape.denominator_unresolved,
    ).as_trace_entry()

    assert (shape.measurement_denominator, shape.denominator_unresolved) == (named, unresolved)
    assert measure_is_count(list(stated_five_tuples([entry]).values())) is count
