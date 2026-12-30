"""The promote samples a posted axis's values across the shape's five-tuple family only for a
shape the code index does not carry, the one shape whose slot taxonomy grounding reads
(`definition_shape._reads_slot_taxonomy`).

The recorded set is every declared composite's table identity and component identities,
derived from one composite identity per declaration (`dfo_data_tools.indexes.code_index.model.composites`), over a fixture
graph holding every StatVar of the fixture code index. The OECD headline's identities post a
`dacTypeOfFinance` slot their members do not declare, so they are the ones that reach the
sample.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.families.values import measure_election
from dfo_apis.search.families.values.bound_values import served_members
from dfo_apis.search.families.values.measure_families import log_refused_election
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.indexes.code_index.model.composites import component_identities, table_identity
from dfo_data_tools.indexes.code_index.model.declarations import COMPOSITES
from dfo_data_tools.indexes.code_index.model.five_tuples import row_five_tuple
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.code_index.views.members import SourceNotInFamily
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, RoleNames
from dfo_data_tools.indexes.statvar_members.logged import UNINDEXED, logged_five_tuple
from dfo_data_tools.indexes.statvar_members.types import FIVE_TUPLE_MEMBERS, FiveTuple
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from search.engine.region import definition_shape
from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.state import EngineOptions
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.search.support._axis_doubles import (
    AxisConfirmingGraphReader,
    axis_confirming_reader,
)
from tests.apis.search.support._base_identity import (
    PERSON_COUNT_SHAPE,
    make_identity,
    subject_entity,
)
from tests.apis.search.support._builders import unbound_slot
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    build_coverage_index,
    empty_coverage_snapshot,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import walk_arcs, walk_options
from tests.data_tools.indexes.code_index.aid_identity import education_aid_identity
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


USA = "country/USA"
_KEN = "country/KEN"
_CRS_INCLUSIVE, _DAC2A_INCLUSIVE, _DAC2A_BILATERAL, HEADLINE = (c.provenance for c in COMPOSITES)
YEARS = list(range(2005, 2025))
_WINDOW = {"kind": "range", "start_year": 2015, "end_year": 2020}

# Sorts ahead of every fixture StatVar, so the family page holds it.
_SAMPLED_MEMBER = "0_sampled_family_member"


def _value(prop: str, ref: str) -> dict:
    return {"property": prop, "binding": {"state": "value", "ref": ref}}


def _shape(measured_property: str) -> dict:
    return {
        "kind": "statvar_schema",
        "population_type": "FinancialFlow",
        "measured_property": measured_property,
        "stat_type": "measuredValue",
        "measurement_qualifier": "Nominal",
    }


def composites() -> dict[str, dict]:
    """One identity per declared composite (`COMPOSITES`)."""
    crs = education_aid_identity(source=_CRS_INCLUSIVE)
    crs["entities"] = {"origin": [USA], "destination": [_KEN]}
    return {
        _CRS_INCLUSIVE: crs,
        _DAC2A_INCLUSIVE: {
            "identity_version": "spec1",
            "shape": _shape("amount"),
            "slots": [
                _value("dac2aAidType", "DAC2aAidType206"),
                _value("financialFlowType", "Disbursement"),
                _value("nettingBasis", "Net"),
            ],
            "entities": {"origin": [USA], "destination": [_KEN]},
            "requested_window": _WINDOW,
            "facets": {"provenance": {"state": "value", "ref": _DAC2A_INCLUSIVE}},
        },
        # A donor's total aid as the website posts it.
        HEADLINE: {
            "identity_version": "spec1",
            "shape": _shape("amount"),
            "slots": [
                _value("dac1AidType", "DAC1AidType1010"),
                {"property": "dacTypeOfFinance", "binding": {"state": "unbound"}},
                _value("financialFlowType", "Disbursement"),
                _value("nettingBasis", "Net"),
            ],
            "entities": {"origin": [USA]},
            "requested_window": _WINDOW,
            "facets": {"provenance": {"state": "value", "ref": HEADLINE}},
        },
    }


def _recorded_identities() -> dict[str, dict]:
    index = get_index()
    identities: dict[str, dict] = {}
    for ref, document in composites().items():
        identities[f"{ref}:table"] = dict(table_identity(index, document).identity)
        for component in component_identities(index, document) or ():
            identities[f"{ref}:{component.role}"] = dict(component.identity)
    return identities


_RECORDED = _recorded_identities()
_HEADLINE_NET = _RECORDED[f"{HEADLINE}:headline_net"]


def _nodes(*dcids: str) -> dict:
    return {"nodes": [{"dcid": dcid} for dcid in dcids]}


def member_node(row) -> dict:
    return {
        "label": row.dcid,
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": _nodes("StatisticalVariable"),
            "name": {"nodes": [{"value": row.dcid}]},
            "populationType": _nodes(row.population_type),
            "measuredProperty": _nodes(row.measured_property),
            "statType": _nodes(row.stat_type),
            "measurementQualifier": _nodes(row.measurement_qualifier),
            "observationProperties": _nodes(*row.observation_properties),
            "constraintProperties": _nodes(*row.constraint_properties),
            **{p: _nodes(v) for p, v in row.constraint_properties.items()},
        },
    }


@pytest.fixture(scope="module")
def graph() -> FakeGraph:
    """The United States, Kenya and every StatVar of the fixture code index."""
    return FakeGraph(
        nodes={
            USA: {"label": "United States", "type": "Country"},
            _KEN: {"label": "Kenya", "type": "Country"},
            **{row.dcid: member_node(row) for row in get_index().statvars},
        }
    )


def _sampled_member(identity: dict) -> dict[str, tuple[str, ...]]:
    """A family member of `identity`'s five-tuple declaring each posted slot at a code the
    index holds for it, so a sample confirms every posted axis."""
    shape = identity["shape"]
    props = [slot["property"] for slot in identity["slots"]]
    codes = {
        prop: next(
            row.constraint_properties[prop]
            for row in get_index().statvars
            if prop in row.constraint_properties
        )
        for prop in props
    }
    return {
        "typeOf": ("StatisticalVariable",),
        "populationType": (shape["population_type"],),
        "measuredProperty": (shape["measured_property"],),
        "statType": (shape["stat_type"],),
        "measurementQualifier": (shape["measurement_qualifier"],),
        "constraintProperties": tuple(props),
        **{prop: (code,) for prop, code in codes.items()},
    }


class SampleReader(FakeMintGraphReader):
    """Records every reverse read at the point of read, and refuses each unless `serve`."""

    def __init__(self, *, serve: bool, arcs) -> None:
        super().__init__(arcs=arcs)
        self.serve = serve
        self.subject_reads: list[str] = []

    def node_subjects(self, dcid, *, property, filters=None, max_results, deadline=None):
        self.subject_reads.append(dcid)
        if not self.serve:
            raise AssertionError(f"reverse read of {dcid!r} requested")
        return super().node_subjects(
            dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
        )


def _coverage(identity: BaseIdentity):
    """Series over 2005 to 2024 for every member a mint of `identity` serves."""
    members = sorted(served_members(identity) or ())
    assert members
    donor_only = not identity.entities.get("destination")
    roles = RoleNames(
        donor="financingProvider", recipient=None if donor_only else "financingRecipient"
    )
    recipient = ABSENT_ENTITY if donor_only else _KEN
    rows = [(dcid, "facet", USA, recipient, YEARS) for dcid in members]
    index = build_coverage_index(rows, role_names=dict.fromkeys(members, roles))
    return FakeCoverageService(index).snapshot()


def _promote(
    identity_document: dict,
    graph: FakeGraph,
    reader: FakeMintGraphReader,
    *,
    option_coverage: bool = False,
):
    identity = BaseIdentity.model_validate(identity_document)
    region = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(identity=identity),
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=_coverage(identity),
        options=EngineOptions(
            materialise_graph=reader,
            deadline=time.monotonic() + 60,
            include_option_coverage=option_coverage,
        ),
    )
    assert region.status == "definite", region.no_data_reason
    return region


def _sample_log(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    return [
        json.loads(record.getMessage().removeprefix("definition family axis sample "))
        for record in caplog.records
        if record.name == definition_shape.__name__
    ]


def test_an_index_carried_shape_never_requests_the_family_sample(
    graph: FakeGraph, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    """The headline's net component binds three slots and posts `dacTypeOfFinance`, which its
    members do not declare, on a five-tuple the index carries: the promote answers without
    the reverse read, and with its options counted asks for no other value of a bound slot."""
    asked: list[object] = []
    monkeypatch.setattr(
        definition_shape, "read_bound_options", lambda *args: asked.append(args) or {}
    )
    caplog.set_level(logging.INFO, logger=definition_shape.__name__)
    reader = SampleReader(serve=False, arcs=walk_arcs(graph))

    _promote(_HEADLINE_NET, graph, reader, option_coverage=True)

    assert asked == []
    assert reader.subject_reads == []
    assert _sample_log(caplog) == []


@pytest.mark.parametrize("key", sorted(_RECORDED))
def test_the_family_sample_leaves_an_index_carried_spec_unchanged(
    key: str, graph: FakeGraph, monkeypatch: pytest.MonkeyPatch
):
    """Forcing the sample open, served by a family member declaring every posted axis,
    yields the Spec the gated promote yields with every reverse read refused. That member is
    outside the index, so the family is read from the graph."""
    identity = _RECORDED[key]
    gated = _promote(identity, graph, SampleReader(serve=False, arcs=walk_arcs(graph)))

    additions: list[dict[str, list[str]]] = []
    sample = definition_shape._family_axis_sample

    def recorded_sample(state, axes):
        found = sample(state, axes)
        additions.append(found.by_axis)
        return found

    monkeypatch.setattr(definition_shape, "_reads_slot_taxonomy", lambda shape: True)
    monkeypatch.setattr(definition_shape, "_family_axis_sample", recorded_sample)
    monkeypatch.setattr(definition_shape, "_listed_axis_values", lambda state, axes: None)
    arcs = {_SAMPLED_MEMBER: _sampled_member(identity), **walk_arcs(graph)}
    sampled = _promote(identity, graph, SampleReader(serve=True, arcs=arcs))

    if key.startswith(HEADLINE):
        assert additions and all(additions), additions
    assert [spec.model_dump(mode="json") for spec in sampled.specs] == [
        spec.model_dump(mode="json") for spec in gated.specs
    ]


@dataclass
class _DeadlineRecordingReader(AxisConfirmingGraphReader):
    """Records each family sample's lead and deadline."""

    sample_reads: list[tuple[str, float | None]] = field(default_factory=list)

    def node_subjects(self, dcid, *, property, filters=None, max_results, deadline=None):
        if max_results == settings().resubmit_axis_sample:
            self.sample_reads.append((dcid, deadline))
        return super().node_subjects(
            dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
        )


@pytest.mark.parametrize("whole", [False, True], ids=["sampled", "whole-family"])
def test_a_shape_the_index_does_not_carry_still_samples_its_family(
    whole: bool, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    """An unbound gender slot on Person/count, which the index does not carry, is confirmed
    by the family sample under the request deadline, and its options are the family's. The log
    line leaves out `count`, a property the index does not know. The menu says more values may
    exist after a sample, and that it is complete after a read of the whole family."""
    if whole:
        monkeypatch.setattr(
            definition_shape,
            "_listed_axis_values",
            lambda state, axes: {"gender": ["Female", "Male"]},
        )
    caplog.set_level(logging.INFO, logger=definition_shape.__name__)
    gender = unbound_slot("how", "gender", "gender")
    inp = DefinitionPayload(
        identity=make_identity(
            PERSON_COUNT_SHAPE, [gender], entities=[subject_entity("country/IND")]
        ),
    )
    family = axis_confirming_reader("Count_Person", "Count_Person_Male", "Count_Person_Female")
    reader = _DeadlineRecordingReader(
        family_arcs=family.family_arcs, inner=family.inner, graph=family.graph
    )
    deadline = time.monotonic() + 60

    region = resolve_definition(
        identity_version="spec1",
        inp=inp,
        graph=FakeGraph(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(
            FakeGraph(), EngineOptions(materialise_graph=reader, deadline=deadline)
        ),
    )

    assert region.status == "definite"
    assert reader.sample_reads == ([] if whole else [("count", deadline)])
    assert _sample_log(caplog) == [{"family_lead": "unindexed", "unconfirmed_axes": 1}]
    (gender_options,) = (
        so
        for so in region.specs[0].resolved.slot_options
        if so.key.property is not None and so.key.property.ref == "gender"
    )
    assert {option.value.ref.ref for option in gender_options.options} == {"Male", "Female"}
    assert gender_options.truncated is not whole


_AMOUNT = FiveTuple(
    population_type="FinancialFlow",
    measured_property="amount",
    stat_type="measuredValue",
    measurement_qualifier="Nominal",
)
_RATIO = dataclasses.replace(_AMOUNT, measurement_denominator="Count_Person")
_UNQUALIFIED = dataclasses.replace(_AMOUNT, measurement_qualifier=None)
_FAMILIES = (
    _AMOUNT,
    _RATIO,
    _UNQUALIFIED,
    dataclasses.replace(_AMOUNT, measurement_qualifier="RealValue"),
    dataclasses.replace(_AMOUNT, measured_property="grantEquivalent"),
    dataclasses.replace(_AMOUNT, population_type="FinancialPosition"),
    dataclasses.replace(_AMOUNT, stat_type="meanValue"),
)


def _family_row(name: str, five_tuple: FiveTuple) -> StatVarRow:
    return StatVarRow(
        dcid=f"Family_{name}",
        population_type=cast(str, five_tuple.population_type),
        measured_property=cast(str, five_tuple.measured_property),
        stat_type=five_tuple.stat_type,
        measurement_qualifier=five_tuple.measurement_qualifier,
        measurement_denominator=five_tuple.measurement_denominator,
        observation_properties=(),
        constraint_properties={"flowKind": f"Kind_{name}"},
    )


# Every five-tuple in turn down the dcids, held in reverse dcid order, so table order is not
# the graph's. Two names of `_AMOUNT` differ in case alone, held against code point order.
_FAMILY_ROWS = (
    *(
        _family_row(f"{number:04}", _FAMILIES[number % len(_FAMILIES)])
        for number in reversed(range(700))
    ),
    _family_row("0000_total", _AMOUNT),
    _family_row("0000_Total", _AMOUNT),
)


def _family_index(*, listed: frozenset[FiveTuple]):
    """An index of `_FAMILY_ROWS` alone, about half the rows of each five-tuple in `listed`
    listed ones and every other row an index row."""
    index = copy.copy(get_index())
    held = [
        row
        for place, row in enumerate(_FAMILY_ROWS)
        if place // len(_FAMILIES) % 2 and row_five_tuple(row) in listed
    ]
    index.statvars = tuple(row for row in _FAMILY_ROWS if row not in held)
    index.listed_statvars = tuple(held)
    index.listed_by_five_tuple = {
        five_tuple: tuple(row for row in held if row_five_tuple(row) == five_tuple)
        for five_tuple in listed
    }
    return index


def _sample_family(
    ft: FiveTuple,
    listed: frozenset[FiveTuple],
    monkeypatch: pytest.MonkeyPatch,
    *,
    qualifier: str | None,
) -> tuple[list[str], list[str]]:
    """The sampled values of `flowKind`, and the leads of the reverse reads made for them."""
    index = _family_index(listed=listed)
    monkeypatch.setattr(measure_election, "get_index", lambda: index)
    reader = SampleReader(
        serve=True,
        arcs={
            row.dcid: {
                prop: tuple(node["dcid"] for node in arc["nodes"] if node.get("dcid"))
                for prop, arc in member_node(row)["arcs"].items()
            }
            | {"measurementDenominator": tuple(filter(None, [row.measurement_denominator]))}
            for row in _FAMILY_ROWS
        },
    )
    state = SimpleNamespace(
        ft=ft,
        materialise_graph=reader,
        deadline=None,
        family_measurement_qualifiers=frozenset({qualifier}),
    )
    sample = definition_shape._family_axis_sample(cast(Any, state), ("flowKind", "undeclared"))
    assert sample.by_axis.keys() <= {"flowKind"}
    assert sample.whole is not bool(reader.subject_reads)
    return sample.by_axis.get("flowKind", []), reader.subject_reads


@pytest.mark.parametrize(
    "ft", [_AMOUNT, _RATIO, _UNQUALIFIED], ids=["amount", "denominator", "no-qualifier"]
)
def test_a_listed_family_gives_every_value_its_variables_declare(
    ft: FiveTuple, monkeypatch: pytest.MonkeyPatch
):
    """An index that lists the five-tuple gives the values of its whole family and of no
    other, with no reverse read. They start with those the graph sample gives, in its order."""
    qualifier = ft.measurement_qualifier
    whole, reads = _sample_family(ft, frozenset({ft}), monkeypatch, qualifier=qualifier)
    assert reads == []
    assert whole == [
        f"Kind_{dcid.removeprefix('Family_')}"
        for dcid in sorted(row.dcid for row in _FAMILY_ROWS if row_five_tuple(row) == ft)
    ]

    sampled, reads = _sample_family(ft, frozenset(), monkeypatch, qualifier=qualifier)
    assert reads == ["amount"]
    assert 0 < len(sampled) < len(whole)
    assert whole[: len(sampled)] == sampled


@pytest.mark.parametrize(
    ("ft", "listed", "qualifier"),
    [(_AMOUNT, _RATIO, "Nominal"), (_UNQUALIFIED, _UNQUALIFIED, UNRESOLVED_NODE)],
    ids=["another-denominator-listed", "unresolved-qualifier"],
)
def test_a_family_the_index_may_lack_members_of_is_read_from_the_graph(
    ft: FiveTuple, listed: FiveTuple, qualifier: str, monkeypatch: pytest.MonkeyPatch
):
    _values, reads = _sample_family(ft, frozenset({listed}), monkeypatch, qualifier=qualifier)

    assert reads == ["amount"]


@pytest.mark.parametrize("member", FIVE_TUPLE_MEMBERS)
def test_a_log_line_names_only_the_five_tuple_members_the_index_knows(member: str):
    """A member no indexed StatVar states can be the caller's text, whichever member it is."""
    indexed = next(iter(get_index().datasets_by_five_tuple))

    assert logged_five_tuple(indexed) == indexed
    assert logged_five_tuple(FiveTuple()) == FiveTuple()
    posted = dataclasses.replace(indexed, **{member: "callerTypedThisText"})
    assert logged_five_tuple(posted) == dataclasses.replace(indexed, **{member: UNINDEXED})


@pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "unknown"])
def test_a_refused_election_logs_only_a_source_the_index_knows(
    caplog: pytest.LogCaptureFixture, indexed: bool
):
    source = min(get_index().datasets) if indexed else "callerTypedThisText"

    log_refused_election(SourceNotInFamily(source=source, candidates=("dc/base/Published",)))

    (record,) = caplog.records
    assert (source in record.getMessage()) is indexed
