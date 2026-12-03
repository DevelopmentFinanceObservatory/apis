"""Offline tests for code_index/export.py. Drives a small in-memory
fake reader (`_FakeGraph`) implementing only the `ExportReader` surface the
export actually calls (`node_subjects`, `node_arcs_many` and `node_arcs_batch`).
Nothing here opens a socket.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import re
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import pytest

from code_index.composites import provenance_datasets
from code_index.declarations import (
    BROAD_READINGS,
    CODE_SYSTEMS,
    CONCEPTS,
    CRS_INCLUSIVE,
    DAC2A_BILATERAL,
    DATASETS,
    MEASURE_VALUE_TEXT,
    PARTY_KIND_OVERRIDES,
    PARTY_TYPE_KINDS,
    PRIVATE_PROVIDERS,
    QUANTITIES,
    TOTAL_GROUPS,
    WHOLE_POPULATION_TOTALS,
    WHOLE_TOTAL_SETS,
    CodeSystemConfig,
    DeclaredParent,
    KindOverride,
    MeasureValueText,
    TotalGroup,
    WholePopulationTotal,
    WholeWindow,
)
from code_index.export import (
    DECLARED_PARENT_IN_GRAPH,
    PARTY_KIND_UNRESOLVED,
    PARTY_PARENT_CYCLE,
    PARTY_PARENT_NOT_ONE,
    SOURCE_CODE_UNIT_CONFLICT,
    WHOLE_MARKER_IN_COMPOSITE,
    CoverageJoin,
    ExportRefused,
    PartyPublication,
    _apply_concept_groups,
    _check_quantities,
    _minimal_system_sets,
    _partly_stated_value_to_dict,
    _synonym_groups,
    _validate_declared_defaults,
    _verify_axis_coverage,
    _verify_constraint_axis_values_preferred,
    _verify_measure_label_named_values,
    _verify_measure_nouns,
    _verify_measure_partition_labels,
    check_composite_whole_totals,
    content_hash,
    enumerate_statvar_dcids,
    export_code_system,
    export_graph_blocks,
    export_index,
    export_measure_values,
    export_source_codes,
    export_statvars,
    export_value_parents,
    stamp_counts,
    strip_system_suffix,
    unkinded_reads,
    verify_one_unit_per_dataset_code,
)
from code_index.loader import IndexFormatError, parse_index, parse_measure_axes
from code_index.query import CodeIndex
from code_index.shared import get_index
from code_index.types import (
    BroadReading,
    Concept,
    ConceptMember,
    DatasetDeclaration,
    DeclaredDefault,
    ImpliedValue,
    IndexStamp,
    MeasureAxis,
    MeasurePartitionLabel,
    MemberCodes,
    NationalCurrency,
    PartlyStatedValue,
    PartyClass,
    PartyKind,
    PartyRow,
    ShapeSlotDefault,
    WholeMarker,
    WholeTotalSet,
)
from dfo_platform.roles import RoleAxis
from materialise.graph import (
    UNRESOLVED_NODE,
    GraphNotAdvancingError,
    GraphReadError,
    SubjectPage,
)
from tests.code_index.support import (
    INDEX_FIXTURE,
    load_index,
    load_measure_axes,
    unstated_implied_values,
)


@dataclass
class _FakeGraph:
    """Hold graph nodes as dcid-keyed out-arcs and implement filtered reverse reads.

    `page_size` returns a sorted truncated sample like the live graph. `truncate` forces that
    result at any size; `not_advancing` raises on oversized reads, and `read_error` always raises.
    `unreadable` nodes appear in reverse reads but their forward read returns no node.
    `calls` records each reverse read and its filters. `wire_arcs` holds the full forward reads
    `node_arcs_batch` returns, in the graph's wire shape, whose values carry their provenance.
    """

    forward_arcs: dict[str, dict[str, tuple[str, ...]]]
    page_size: int | None = None
    truncate: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    not_advancing: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    read_error: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    unreadable: frozenset[str] = field(default_factory=frozenset)
    calls: list[tuple[str, str, tuple[tuple[str, str], ...] | None]] = field(default_factory=list)
    wire_arcs: dict[str, dict] = field(default_factory=dict)

    def node_arcs_batch(self, dcids):
        return {dcid: self.wire_arcs.get(dcid) for dcid in dcids}

    def node_subjects(self, dcid, *, property, filters=None, max_results):
        key = (dcid, property)
        filter_items = tuple(sorted(filters.items())) if filters else None
        self.calls.append((dcid, property, filter_items))
        if key in self.read_error:
            raise GraphReadError(f"transport failure reading {dcid}/{property}")
        subjects = sorted(
            subject
            for subject, arcs in self.forward_arcs.items()
            if dcid in arcs.get(property, ())
            and all(value in arcs.get(fkey, ()) for fkey, value in (filters or {}).items())
        )
        size_exceeded = self.page_size is not None and len(subjects) > self.page_size
        oversized = key in self.truncate or size_exceeded
        if oversized and key in self.not_advancing:
            raise GraphNotAdvancingError(
                f"{dcid}/{property} not advancing", dcid=dcid, property=property
            )
        if key in self.truncate:
            return SubjectPage(dcids=tuple(subjects[:max_results]), truncated=True)
        if size_exceeded:
            return SubjectPage(dcids=tuple(subjects[: self.page_size]), truncated=True)
        return SubjectPage(dcids=tuple(subjects), truncated=False)

    def node_arcs_many(
        self,
        dcids,
        *,
        properties,
        individual_probe_budget=None,
        deadline: float | None = None,
    ):
        # Collapse duplicate arcs in first-seen order, as the live graph read boundary does.
        result = {}
        for dcid in dcids:
            arcs = None if dcid in self.unreadable else self.forward_arcs.get(dcid)
            if arcs is None:
                result[dcid] = None
            else:
                result[dcid] = {p: tuple(dict.fromkeys(arcs.get(p, ()))) for p in properties}
        return result

    def node_names_many(
        self,
        dcids,
        *,
        deadline: float | None = None,
    ):
        result = {}
        for dcid in dict.fromkeys(dcids):
            arcs = self.forward_arcs.get(dcid, {})
            result[dcid] = tuple(
                dict.fromkeys(
                    value for prop in ("name", "alternateName") for value in arcs.get(prop, ())
                )
            )
        return result


_TEST_PROVENANCE = "provenance/TestDataset"
_TEST_DATASETS = (
    DatasetDeclaration(
        id=_TEST_PROVENANCE,
        label="Test dataset",
        description="A test table.",
        opt_in=False,
        absent_observation="zero",
        account="provider",
        rank=0,
    ),
)


def _covered(graph: _FakeGraph, provenance: str = _TEST_PROVENANCE) -> CoverageJoin:
    """A coverage build that holds series under `provenance` for every node of `graph`."""
    return CoverageJoin(provenances=dict.fromkeys(graph.forward_arcs, (provenance,)), parties={})


_HIERARCHICAL = CodeSystemConfig(
    code_system="sysHier",
    enum_dcid="SysHierEnum",
    expected_hierarchical=True,
    disjoint_from_children=True,
    summable=True,
    absent_reading="not_declared",
    declared_by_every_statvar_of=(_TEST_PROVENANCE,),
    plain_name="hier",
)
_FLAT = CodeSystemConfig(
    code_system="sysFlat",
    enum_dcid="SysFlatEnum",
    expected_hierarchical=False,
    disjoint_from_children=True,
    summable=True,
    absent_reading="not_declared",
    declared_by_every_statvar_of=(_TEST_PROVENANCE,),
    plain_name="flat",
)


def _two_system_graph() -> _FakeGraph:
    """Build one hierarchical and one flat code system plus four StatVars.

    Two disbursement rows and two commitment rows exercise shape fields. One disbursement carries
    `nettingBasis`. Constraint values are typed nodes. Each StatVar has `typeOf: StatisticalVariable`.
    """
    return _FakeGraph(
        forward_arcs={
            "Disbursement": {"typeOf": ("FinancialFlowTypeEnum",)},
            "Gross": {"typeOf": ("NettingBasisEnum",)},
            "Commitment": {"typeOf": ("FinancialObligationTypeEnum",)},
            "SysHierRoot": {
                "typeOf": ("SysHierEnum",),
                "classificationCode": ("100",),
                "name": ("root sector (CRS Hier)",),
                "alternateName": ("Root Sector",),
            },
            "SysHierChild": {
                "typeOf": ("SysHierEnum",),
                "classificationCode": ("110",),
                "name": ("child sector (CRS Hier)",),
                "alternateName": ("Child Sector", "root sector"),
                "specializationOf": ("SysHierRoot",),
            },
            "SysFlatA": {
                "typeOf": ("SysFlatEnum",),
                "classificationCode": ("10",),
                "name": ("flat alpha (CRS Flat)",),
                "alternateName": (),
            },
            "SysFlatB": {
                "typeOf": ("SysFlatEnum",),
                "classificationCode": ("20",),
                "name": ("flat beta (CRS Flat)",),
                "alternateName": (),
            },
            "SV_Disbursement_Gross": {
                "typeOf": ("StatisticalVariable",),
                "sysHier": ("SysHierChild",),
                "sysFlat": ("SysFlatA",),
                "constraintProperties": ("sysHier", "sysFlat", "financialFlowType", "nettingBasis"),
                "populationType": ("FinancialFlow",),
                "measuredProperty": ("amount",),
                "statType": ("measuredValue",),
                "measurementQualifier": ("Nominal",),
                "observationProperties": ("financingProvider", "financingRecipient"),
                "financialFlowType": ("Disbursement",),
                "nettingBasis": ("Gross",),
            },
            "SV_Disbursement_NoNetting": {
                "typeOf": ("StatisticalVariable",),
                "sysHier": ("SysHierChild",),
                "sysFlat": ("SysFlatA",),
                "constraintProperties": ("sysHier", "sysFlat", "financialFlowType"),
                "populationType": ("FinancialFlow",),
                "measuredProperty": ("amount",),
                "statType": ("measuredValue",),
                "measurementQualifier": ("Nominal",),
                "observationProperties": ("financingProvider", "financingRecipient"),
                "financialFlowType": ("Disbursement",),
            },
            "SV_Commitment_Obligation": {
                "typeOf": ("StatisticalVariable",),
                "sysHier": ("SysHierRoot",),
                "sysFlat": ("SysFlatB",),
                "constraintProperties": ("sysHier", "sysFlat", "financialObligationType"),
                "populationType": ("FinancialObligation",),
                "measuredProperty": ("amount",),
                "statType": ("measuredValue",),
                "measurementQualifier": ("Nominal",),
                "observationProperties": ("financingProvider", "financingRecipient"),
                "financialObligationType": ("Commitment",),
            },
            "SV_Commitment_NoFlow": {
                "typeOf": ("StatisticalVariable",),
                "sysHier": ("SysHierRoot",),
                "sysFlat": ("SysFlatB",),
                "constraintProperties": ("sysHier", "sysFlat", "financialObligationType"),
                "populationType": ("FinancialObligation",),
                "measuredProperty": ("amount",),
                "statType": ("measuredValue",),
                "measurementQualifier": ("RealValue",),
                "observationProperties": ("financingProvider", "financingRecipient"),
                "financialObligationType": ("Commitment",),
            },
        },
    )


# --- Happy path, round-trips through the loader ---


def test_export_index_round_trips_through_load_index(tmp_path: Path):
    graph = _two_system_graph()
    document = export_index(
        graph,
        party_reader=graph,
        coverage=_covered(graph),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=(),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )

    out = tmp_path / "index.json"
    out.write_text(json.dumps(document))
    index = load_index(out)

    assert index.stamp.graph_endpoint == "https://fake.example"
    assert index.stamp.code_counts == {"sysHier": 2, "sysFlat": 2}
    assert index.stamp.statvar_shape_counts == {"sysHier": 4, "sysFlat": 4}
    assert {row.dcid for row in index.codes} == {
        "SysHierRoot",
        "SysHierChild",
        "SysFlatA",
        "SysFlatB",
    }
    assert {row.dcid for row in index.statvars} == {
        "SV_Disbursement_Gross",
        "SV_Disbursement_NoNetting",
        "SV_Commitment_Obligation",
        "SV_Commitment_NoFlow",
    }

    child = index.code_by_dcid("SysHierChild")
    assert child is not None
    assert child.label == "child sector"
    assert child.parent == "SysHierRoot"


def test_hierarchical_code_row_carries_stripped_label_and_synonyms():
    graph = _two_system_graph()
    declaration, rows = export_code_system(graph, _HIERARCHICAL)
    by_dcid = {row["dcid"]: row for row in rows}

    assert declaration["hierarchical"] is True
    root = by_dcid["SysHierRoot"]
    assert root["label"] == "root sector"
    assert root["synonyms"] == ["Root Sector"]
    assert root["parent"] is None

    child = by_dcid["SysHierChild"]
    assert child["label"] == "child sector"
    assert child["parent"] == "SysHierRoot"


@pytest.mark.parametrize(
    ("classification_codes", "uncoded", "codes", "expected"),
    [
        (True, frozenset(), ("10",), "10"),
        (True, frozenset(), (), ExportRefused),
        (False, frozenset(), (), None),
        (False, frozenset(), ("10",), ExportRefused),
        (True, frozenset({"SysFlatA"}), (), None),
        (True, frozenset({"SysFlatB"}), (), ExportRefused),
        (True, frozenset({"SysFlatA"}), ("10",), ExportRefused),
        (False, frozenset({"SysFlatA"}), (), ExportRefused),
    ],
)
def test_a_code_row_carries_a_classification_code_exactly_when_its_system_declares_them(
    classification_codes: bool,
    uncoded: frozenset[str],
    codes: tuple[str, ...],
    expected: str | type | None,
):
    graph = _FakeGraph(
        forward_arcs={
            "SysFlatA": {
                "typeOf": ("SysFlatEnum",),
                "classificationCode": codes,
                "name": ("flat alpha",),
            },
        }
    )
    config = dataclasses.replace(_FLAT, classification_codes=classification_codes, uncoded=uncoded)
    if expected is ExportRefused:
        with pytest.raises(ExportRefused, match="SysFlat"):
            export_code_system(graph, config)
    else:
        _, rows = export_code_system(graph, config)
        assert [row["code"] for row in rows] == [expected]


_OBJECTIVE_PROVENANCE = "provenance/ObjectiveDataset"
_OBJECTIVE = CodeSystemConfig(
    code_system="objective",
    enum_dcid="ObjectiveEnum",
    expected_hierarchical=True,
    disjoint_from_children=False,
    summable=False,
    absent_reading="not_declared",
    declared_by_every_statvar_of=(_OBJECTIVE_PROVENANCE,),
    plain_name="objective",
    classification_codes=False,
)


def test_a_system_without_codes_round_trips_beside_coded_systems_on_one_five_tuple():
    """The objective rows share the disbursement five-tuple with the coded systems' rows and
    carry no code, as the climate policy objectives do. The index orders them by dcid, finds
    none by code, and reads the total alone for a binding of it."""
    graph = _two_system_graph()
    objective_shape = {
        **graph.forward_arcs["SV_Disbursement_Gross"],
        "constraintProperties": ("objective", "financialFlowType", "nettingBasis"),
    }
    del objective_shape["sysHier"], objective_shape["sysFlat"]
    graph.forward_arcs |= {
        "ObjectiveTotal": {"typeOf": ("ObjectiveEnum",), "name": ("all objectives",)},
        **{
            dcid: {
                "typeOf": ("ObjectiveEnum",),
                "name": (name,),
                "specializationOf": ("ObjectiveTotal",),
            }
            for dcid, name in (("ObjectiveB", "adaptation only"), ("ObjectiveA", "mitigation"))
        },
        **{
            f"SV_Objective_{value}": {**objective_shape, "objective": (value,)}
            for value in ("ObjectiveTotal", "ObjectiveA", "ObjectiveB")
        },
    }
    covered = _covered(graph)
    provenances = {
        dcid: (_OBJECTIVE_PROVENANCE,) if dcid.startswith("SV_Objective_") else held
        for dcid, held in covered.provenances.items()
    }
    document = export_index(
        graph,
        party_reader=graph,
        coverage=CoverageJoin(provenances=provenances, parties={}),
        datasets=(
            *_TEST_DATASETS,
            dataclasses.replace(_TEST_DATASETS[0], id=_OBJECTIVE_PROVENANCE, rank=1),
        ),
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL, _FLAT, _OBJECTIVE),
        measure_axes=(),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )
    index = parse_index(document)

    assert [row.code for row in index.codes_by_system["objective"]] == [None, None, None]
    assert [row.dcid for row in index.codes_by_system["objective"]] == [
        "ObjectiveA",
        "ObjectiveB",
        "ObjectiveTotal",
    ]
    assert [row.dcid for row in index.children("ObjectiveTotal")] == ["ObjectiveA", "ObjectiveB"]
    assert index.expansion("ObjectiveTotal") == ("ObjectiveTotal",)
    assert {row.dcid for row in index.statvars if _OBJECTIVE_PROVENANCE in row.datasets} == {
        "SV_Objective_ObjectiveTotal",
        "SV_Objective_ObjectiveA",
        "SV_Objective_ObjectiveB",
    }


# --- The flat system's false case ---


def test_flat_system_derives_hierarchical_false_and_every_code_has_no_parent():
    graph = _two_system_graph()
    declaration, rows = export_code_system(graph, _FLAT)

    assert declaration["hierarchical"] is False
    assert all(row["parent"] is None for row in rows)


def test_hierarchical_declared_disagreement_raises_naming_both_values():
    graph = _two_system_graph()
    # sysFlat's own codes carry no specializationOf, so declaring it
    # hierarchical=True disagrees with what the data derives.
    wrong = CodeSystemConfig(
        code_system="sysFlat",
        enum_dcid="SysFlatEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="flat",
    )
    with pytest.raises(ExportRefused, match=r"derived hierarchical=False.*expected value True"):
        export_code_system(graph, wrong)


@pytest.mark.parametrize(
    ("pairs", "message"),
    [
        ((("SysFlatA", "SysFlatMissing"),), "does not enumerate"),
        ((("SysFlatA", "SysFlatA"),), "within themselves"),
    ],
)
def test_the_export_refuses_a_nesting_of_codes_the_system_lacks(pairs, message):
    with pytest.raises(ExportRefused, match=message):
        export_code_system(_two_system_graph(), dataclasses.replace(_FLAT, nested_within=pairs))


# --- A parent DFO declares where the graph holds none ---

_FLAT_WITH_PARENT = dataclasses.replace(
    _FLAT,
    expected_hierarchical=True,
    declared_parents=(
        DeclaredParent(
            dcid="SysFlatBoth",
            name="both flats (CRS Flat)",
            children=("SysFlatA", "SysFlatB"),
            definition="Alpha and beta together.",
        ),
    ),
    # A declared parent has no publisher code, so a graph node of it carries none.
    uncoded=frozenset({"SysFlatBoth"}),
)


def test_a_declared_parent_exports_uncoded_and_its_children_read_under_it():
    """The parent exports as a code row with no code, its children name it as their parent
    as a graph `specializationOf` arc would, and the system derives hierarchical, so a
    binding of the parent reads both children."""
    graph = _two_system_graph()

    declaration, rows = export_code_system(graph, _FLAT_WITH_PARENT)

    by_dcid = {row["dcid"]: row for row in rows}
    assert declaration["hierarchical"] is True
    assert by_dcid["SysFlatBoth"] | {"synonyms": None} == {
        "dcid": "SysFlatBoth",
        "code_system": "sysFlat",
        "code": None,
        "label": "both flats",
        "synonyms": None,
        "short_name": None,
        "parent": None,
        "definition": "Alpha and beta together.",
        "also_called": [],
    }
    assert {dcid: row["parent"] for dcid, row in by_dcid.items()} == {
        "SysFlatA": "SysFlatBoth",
        "SysFlatB": "SysFlatBoth",
        "SysFlatBoth": None,
    }
    document = export_index(
        graph,
        party_reader=graph,
        coverage=_covered(graph),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL, _FLAT_WITH_PARENT),
        measure_axes=(),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )
    index = parse_index(document)
    assert index.expansion("SysFlatBoth") == ("SysFlatBoth", "SysFlatA", "SysFlatB")


@pytest.mark.parametrize(
    ("node", "arcs", "rows"),
    [
        pytest.param(
            "SysFlatRoot",
            {"typeOf": ("SysFlatEnum",), "classificationCode": ("1",), "name": ("flat root",)},
            (("SysFlatA", "SysFlatRoot"),),
            id="graph-parent-of-a-child",
        ),
        pytest.param(
            "SysFlatBoth",
            {"typeOf": ("SysFlatEnum",), "name": ("both flats",)},
            (("SysFlatBoth",),),
            id="graph-node-of-the-parent",
        ),
    ],
)
def test_the_export_refuses_a_declared_parent_once_the_graph_holds_one(node, arcs, rows):
    """A parent the graph holds replaces DFO's, so the declaration cannot outlive it."""
    graph = _two_system_graph()
    graph.forward_arcs[node] = arcs
    if node == "SysFlatRoot":
        graph.forward_arcs["SysFlatA"]["specializationOf"] = ("SysFlatRoot",)

    with pytest.raises(ExportRefused) as refused:
        export_code_system(graph, _FLAT_WITH_PARENT)

    assert (refused.value.code, refused.value.rows) == (DECLARED_PARENT_IN_GRAPH, rows)


def _graph_holding_declared_parent(*children: str) -> _FakeGraph:
    """The two-system graph with a `SysFlatBoth` node, the declared parent's dcid, that the
    named `children` specialise."""
    graph = _two_system_graph()
    graph.forward_arcs["SysFlatBoth"] = {"typeOf": ("SysFlatEnum",), "name": ("both flats",)}
    for child in children:
        graph.forward_arcs[child]["specializationOf"] = ("SysFlatBoth",)
    return graph


def test_the_export_takes_a_graph_parent_with_the_declared_id_and_children():
    """Once the graph holds the declared parent with the declared children, its node is the
    parent: the export lists it once and the declaration stays valid beside it."""
    graph = _graph_holding_declared_parent("SysFlatA", "SysFlatB")

    _, rows = export_code_system(graph, _FLAT_WITH_PARENT)

    assert [row["dcid"] for row in rows].count("SysFlatBoth") == 1
    assert {row["dcid"]: row["parent"] for row in rows} == {
        "SysFlatA": "SysFlatBoth",
        "SysFlatB": "SysFlatBoth",
        "SysFlatBoth": None,
    }


def test_the_export_refuses_a_graph_parent_with_the_declared_id_and_other_children():
    """A graph node of the declared dcid that covers only one of the declared children
    contradicts the declaration, so the export refuses."""
    graph = _graph_holding_declared_parent("SysFlatA")

    with pytest.raises(ExportRefused) as refused:
        export_code_system(graph, _FLAT_WITH_PARENT)

    assert (refused.value.code, refused.value.rows) == (
        DECLARED_PARENT_IN_GRAPH,
        (("SysFlatBoth",),),
    )


def test_the_export_refuses_two_declared_parents_of_one_child_as_a_declaration_error():
    """Two declared parents naming one child contradict each other, which the graph cannot
    settle, so the refusal names the declaration and no graph parent."""
    graph = _two_system_graph()
    second = DeclaredParent(
        dcid="SysFlatAlpha", name="alpha (CRS Flat)", children=("SysFlatA",), definition="A."
    )
    config = dataclasses.replace(
        _FLAT_WITH_PARENT, declared_parents=(*_FLAT_WITH_PARENT.declared_parents, second)
    )

    with pytest.raises(ExportRefused, match="more than one parent of one child") as refused:
        export_code_system(graph, config)

    assert refused.value.code is None


def _graph_without_flat_codes(*kept: str) -> _FakeGraph:
    """The two-system graph holding only the `kept` codes of `SysFlatEnum`."""
    graph = _two_system_graph()
    for dcid in ("SysFlatA", "SysFlatB"):
        if dcid not in kept:
            del graph.forward_arcs[dcid]
    return graph


@pytest.mark.parametrize(
    ("opt_in", "kept", "absent"),
    [
        pytest.param(True, (), True, id="opt-in-no-codes"),
        pytest.param(True, ("SysFlatA",), False, id="opt-in-partial-children"),
        pytest.param(False, (), False, id="not-opt-in-no-codes"),
    ],
)
def test_only_an_opt_in_system_the_graph_gives_no_code_exports_as_absent(opt_in, kept, absent):
    """An opt-in system's dataset may not be imported, so its declared parent then has no
    children to hold. A graph holding any of its codes, or a system that is not opt-in, keeps
    the refusal of a declared parent's missing children."""
    graph = _graph_without_flat_codes(*kept)
    config = dataclasses.replace(_FLAT_WITH_PARENT, opt_in=opt_in)

    if absent:
        assert export_code_system(graph, config) is None
    else:
        with pytest.raises(ExportRefused, match="does not enumerate"):
            export_code_system(graph, config)


def test_the_index_leaves_out_an_opt_in_system_and_dataset_the_graph_does_not_hold():
    """No declaration, code or default of the absent system reaches the index, nor the
    dataset whose every StatVar would declare it, and the index loads without both."""
    opt_in_provenance = "provenance/OptInDataset"
    graph = _graph_without_flat_codes()
    for row in graph.forward_arcs.values():
        if "sysFlat" in row.get("constraintProperties", ()):
            row["constraintProperties"] = tuple(
                prop for prop in row["constraintProperties"] if prop != "sysFlat"
            )
            del row["sysFlat"]
    opt_in_system = dataclasses.replace(
        _FLAT_WITH_PARENT,
        opt_in=True,
        declared_by_every_statvar_of=(opt_in_provenance,),
        defaults=(DeclaredDefault(code="SysFlatBoth", when_bound_under=(), when_named=("both",)),),
    )
    opt_in_dataset = dataclasses.replace(
        _TEST_DATASETS[0], id=opt_in_provenance, label="Opt-in dataset", opt_in=True, rank=1
    )

    document = export_index(
        graph,
        party_reader=graph,
        coverage=_covered(graph),
        datasets=(*_TEST_DATASETS, opt_in_dataset),
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL, opt_in_system),
        measure_axes=(),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )

    assert [row["code_system"] for row in document["declarations"]] == ["sysHier"]
    assert {row["code_system"] for row in document["codes"]} == {"sysHier"}
    assert [row["id"] for row in document["datasets"]] == [_TEST_PROVENANCE]
    index = parse_index(document)
    assert index.code_by_dcid("SysFlatBoth") is None


def test_the_export_refuses_an_open_slot_default_listed_before_a_named_one():
    """Defaults are tried in order, so one firing on every open slot comes last."""
    named = DeclaredDefault(code="SysHierChild", when_bound_under=(), when_named=("aid",))
    opened = DeclaredDefault(code="SysHierRoot", when_bound_under=(), when_open=True, note="n")
    code_rows_by_system = {"sysHier": [{"dcid": "SysHierRoot"}, {"dcid": "SysHierChild"}]}

    _validate_declared_defaults(
        (dataclasses.replace(_HIERARCHICAL, defaults=(named, opened)),), code_rows_by_system
    )
    with pytest.raises(ExportRefused, match="'SysHierRoot' fires on every open slot"):
        _validate_declared_defaults(
            (dataclasses.replace(_HIERARCHICAL, defaults=(opened, named)),), code_rows_by_system
        )


# --- A parent outside the exported code system ---


def _cross_system_parent_graph() -> _FakeGraph:
    """Point `SysHierChild` at a node in the flat system.

    `SysFlatRoot` has no parent of its own.
    """
    graph = _two_system_graph()
    graph.forward_arcs["SysFlatRoot"] = {
        "typeOf": ("SysFlatEnum",),
        "classificationCode": ("1",),
        "name": ("flat root (CRS Flat)",),
        "alternateName": (),
    }
    graph.forward_arcs["SysHierChild"]["specializationOf"] = ("SysFlatRoot",)
    return graph


def test_exporter_refuses_a_parent_outside_the_exported_code_system():
    """A cross-system parent would make hierarchy walks leave their vocabulary (#852)."""
    graph = _cross_system_parent_graph()

    with pytest.raises(ExportRefused, match=r"SysHierChild.*sysHier.*SysFlatRoot.*SysHierEnum"):
        export_code_system(graph, _HIERARCHICAL)


def test_exporter_accepts_a_parent_the_exporting_enumeration_returned():
    # A parent in the exported system passes.
    graph = _cross_system_parent_graph()
    graph.forward_arcs["SysHierChild"]["specializationOf"] = ("SysHierRoot",)

    _, rows = export_code_system(graph, _HIERARCHICAL)

    by_dcid = {row["dcid"]: row for row in rows}
    assert by_dcid["SysHierChild"]["parent"] == "SysHierRoot"


# --- Truncation refusals (export_code_system's own typeOf read) ---


def test_truncated_typeof_page_raises_export_refused():
    graph = _two_system_graph()
    graph.truncate = frozenset({("SysHierEnum", "typeOf")})
    with pytest.raises(ExportRefused, match="truncated"):
        export_code_system(graph, _HIERARCHICAL, max_results=1)


# --- Recursive partition: never paging a truncated StatVar read ---


def _purpose_config() -> CodeSystemConfig:
    return CodeSystemConfig(
        code_system="sysPurpose",
        enum_dcid="SysPurposeEnum",
        expected_hierarchical=False,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="purpose",
    )


def _finance_config() -> CodeSystemConfig:
    return CodeSystemConfig(
        code_system="sysFinance",
        enum_dcid="SysFinanceEnum",
        expected_hierarchical=False,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="finance",
    )


def _statvar(*, purpose="P1", finance=None, population_type=None) -> dict[str, tuple[str, ...]]:
    arcs: dict[str, tuple[str, ...]] = {"sysPurpose": (purpose,)}
    if finance is not None:
        arcs["sysFinance"] = (finance,)
    if population_type is not None:
        arcs["populationType"] = (population_type,)
    return arcs


def test_partition_fits_one_response_reads_exactly_once():
    graph = _FakeGraph(
        forward_arcs={f"SV_{i}": _statvar() for i in range(3)},
    )
    purpose = _purpose_config()

    dcids, _ = enumerate_statvar_dcids(
        graph, {"sysPurpose": [{"dcid": "P1"}]}, (purpose,), _TEST_DATASETS
    )

    assert dcids == ("SV_0", "SV_1", "SV_2")
    assert graph.calls == [("P1", "sysPurpose", None)]


def test_partition_splits_once_returns_exact_union():
    # Seven P1 subjects exceed page size 5; F1 and F2 partitions contain 4 and 3.
    forward_arcs = {f"SV_F1_{i}": _statvar(finance="F1") for i in range(4)}
    forward_arcs |= {f"SV_F2_{i}": _statvar(finance="F2") for i in range(3)}
    graph = _FakeGraph(forward_arcs=forward_arcs, page_size=5)
    purpose, finance = _purpose_config(), _finance_config()
    # sysPurpose carries three codes (only P1 has StatVars; P2/P3 pad the
    # count) so it is strictly the larger, chosen system even though
    # sysFinance also carries more than one code.
    code_rows_by_system = {
        "sysPurpose": [{"dcid": "P1"}, {"dcid": "P2"}, {"dcid": "P3"}],
        "sysFinance": [{"dcid": "F1"}, {"dcid": "F2"}],
    }

    dcids, _ = enumerate_statvar_dcids(
        graph, code_rows_by_system, (purpose, finance), _TEST_DATASETS
    )

    assert set(dcids) == set(forward_arcs)
    assert ("P1", "sysPurpose", (("sysFinance", "F1"),)) in graph.calls
    assert ("P1", "sysPurpose", (("sysFinance", "F2"),)) in graph.calls


def test_partition_splits_twice_returns_exact_union():
    # P1's 9 subjects split into F1 (6) and F2 (3) at page size 3. F1's first sample includes
    # both populationType values for the second split.
    f1_arcs = {
        "SV_F1_A": _statvar(finance="F1", population_type="PT1"),
        "SV_F1_B": _statvar(finance="F1", population_type="PT2"),
        "SV_F1_C": _statvar(finance="F1", population_type="PT1"),
        "SV_F1_D": _statvar(finance="F1", population_type="PT2"),
        "SV_F1_E": _statvar(finance="F1", population_type="PT1"),
        "SV_F1_F": _statvar(finance="F1", population_type="PT2"),
    }
    f2_arcs = {f"SV_F2_{i}": _statvar(finance="F2") for i in range(3)}
    graph = _FakeGraph(forward_arcs=f1_arcs | f2_arcs, page_size=3)
    purpose, finance = _purpose_config(), _finance_config()
    # sysPurpose carries three codes (only P1 has StatVars; P2/P3 pad the
    # count) so it is strictly the larger, chosen system even though
    # sysFinance also carries more than one code.
    code_rows_by_system = {
        "sysPurpose": [{"dcid": "P1"}, {"dcid": "P2"}, {"dcid": "P3"}],
        "sysFinance": [{"dcid": "F1"}, {"dcid": "F2"}],
    }

    dcids, _ = enumerate_statvar_dcids(
        graph, code_rows_by_system, (purpose, finance), _TEST_DATASETS
    )

    assert set(dcids) == set(f1_arcs) | set(f2_arcs)
    assert (
        "P1",
        "sysPurpose",
        (("populationType", "PT1"), ("sysFinance", "F1")),
    ) in graph.calls
    assert (
        "P1",
        "sysPurpose",
        (("populationType", "PT2"), ("sysFinance", "F1")),
    ) in graph.calls


def test_partition_axes_exhausted_still_truncated_raises_naming_filter_path():
    # Both F1 rows have PT1, leaving a truncated leaf at page size 1 with no axis to split.
    graph = _FakeGraph(
        forward_arcs={
            "SV_F1_A": _statvar(finance="F1", population_type="PT1"),
            "SV_F1_B": _statvar(finance="F1", population_type="PT1"),
        },
        page_size=1,
    )
    purpose, finance = _purpose_config(), _finance_config()
    code_rows_by_system = {"sysPurpose": [{"dcid": "P1"}], "sysFinance": [{"dcid": "F1"}]}

    with pytest.raises(ExportRefused, match="exhausted every partition property") as exc_info:
        enumerate_statvar_dcids(graph, code_rows_by_system, (purpose, finance), _TEST_DATASETS)
    assert "F1" in str(exc_info.value)
    assert "PT1" in str(exc_info.value)


def test_partition_depth_bound_exceeded_raises():
    # A depth limit of 1 blocks the second, populationType split.
    f1_arcs = {
        "SV_F1_A": _statvar(finance="F1", population_type="PT1"),
        "SV_F1_B": _statvar(finance="F1", population_type="PT2"),
        "SV_F1_C": _statvar(finance="F1", population_type="PT1"),
        "SV_F1_D": _statvar(finance="F1", population_type="PT2"),
        "SV_F1_E": _statvar(finance="F1", population_type="PT1"),
        "SV_F1_F": _statvar(finance="F1", population_type="PT2"),
    }
    f2_arcs = {f"SV_F2_{i}": _statvar(finance="F2") for i in range(3)}
    graph = _FakeGraph(forward_arcs=f1_arcs | f2_arcs, page_size=3)
    purpose, finance = _purpose_config(), _finance_config()
    # sysPurpose carries three codes (only P1 has StatVars; P2/P3 pad the
    # count) so it is strictly the larger, chosen system even though
    # sysFinance also carries more than one code.
    code_rows_by_system = {
        "sysPurpose": [{"dcid": "P1"}, {"dcid": "P2"}, {"dcid": "P3"}],
        "sysFinance": [{"dcid": "F1"}, {"dcid": "F2"}],
    }

    with pytest.raises(ExportRefused, match="max_depth=1"):
        enumerate_statvar_dcids(
            graph, code_rows_by_system, (purpose, finance), _TEST_DATASETS, max_partition_depth=1
        )


def test_spine_chosen_by_code_count_not_table_order():
    small = CodeSystemConfig(
        code_system="sysSmall",
        enum_dcid="SysSmallEnum",
        expected_hierarchical=False,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="small",
    )
    big = CodeSystemConfig(
        code_system="sysBig",
        enum_dcid="SysBigEnum",
        expected_hierarchical=False,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="big",
    )
    graph = _FakeGraph(forward_arcs={})
    code_rows_by_system = {
        "sysSmall": [{"dcid": "S1"}],
        "sysBig": [{"dcid": "B1"}, {"dcid": "B2"}, {"dcid": "B3"}],
    }

    # sysSmall is listed first in the table but has fewer codes -- sysBig
    # must be the chosen spine, so its codes are read before sysSmall's.
    enumerate_statvar_dcids(graph, code_rows_by_system, (small, big), _TEST_DATASETS)

    assert graph.calls[:3] == [
        ("B1", "sysBig", None),
        ("B2", "sysBig", None),
        ("B3", "sysBig", None),
    ]
    assert graph.calls[3] == ("S1", "sysSmall", None)


def test_spine_coverage_verification_fires_naming_outside_subject():
    graph = _FakeGraph(
        forward_arcs={
            "SV_1": _statvar(purpose="P1", finance="F1"),
            # Carries sysFinance=F1 but not sysPurpose=P1, so it falls
            # outside the spine-enumerated set.
            "SV_OUTSIDE": {"sysFinance": ("F1",)},
        }
    )
    purpose, finance = _purpose_config(), _finance_config()
    code_rows_by_system = {"sysPurpose": [{"dcid": "P1"}], "sysFinance": [{"dcid": "F1"}]}

    with pytest.raises(ExportRefused) as exc_info:
        enumerate_statvar_dcids(graph, code_rows_by_system, (purpose, finance), _TEST_DATASETS)
    assert "SV_OUTSIDE" in str(exc_info.value)
    assert "F1" in str(exc_info.value)


def test_spine_coverage_skips_non_spine_code_too_large_to_read(capsys):
    # P1's 2 subjects fit page size 3; F1 covers 4, so its verification read is skipped.
    graph = _FakeGraph(
        forward_arcs={
            "SV_1": _statvar(purpose="P1", finance="F1"),
            "SV_2": _statvar(purpose="P1", finance="F1"),
            "SV_3": _statvar(purpose="P2", finance="F1"),
            "SV_4": _statvar(purpose="P2", finance="F1"),
        },
        page_size=3,
    )
    purpose, finance = _purpose_config(), _finance_config()
    code_rows_by_system = {"sysPurpose": [{"dcid": "P1"}], "sysFinance": [{"dcid": "F1"}]}

    dcids, _ = enumerate_statvar_dcids(
        graph, code_rows_by_system, (purpose, finance), _TEST_DATASETS
    )

    assert dcids == ("SV_1", "SV_2")
    assert "skipped 1/1" in capsys.readouterr().err


def test_spine_coverage_skips_non_spine_code_whose_read_is_not_advancing(capsys):
    # F1's oversized verification read raises `GraphNotAdvancingError`, which counts as a skip.
    graph = _FakeGraph(
        forward_arcs={"SV_1": _statvar(purpose="P1", finance="F1")},
        truncate=frozenset({("F1", "sysFinance")}),
        not_advancing=frozenset({("F1", "sysFinance")}),
    )
    purpose, finance = _purpose_config(), _finance_config()
    code_rows_by_system = {"sysPurpose": [{"dcid": "P1"}], "sysFinance": [{"dcid": "F1"}]}

    dcids, _ = enumerate_statvar_dcids(
        graph, code_rows_by_system, (purpose, finance), _TEST_DATASETS
    )

    assert dcids == ("SV_1",)
    assert "skipped 1/1" in capsys.readouterr().err


def test_spine_coverage_continues_past_a_skipped_code_to_a_later_one():
    # F1's read is skipped, but F2 must still find `SV_OUTSIDE`.
    # The equal code counts keep sysPurpose as the spine (first in the tuple).
    graph = _FakeGraph(
        forward_arcs={
            "SV_1": _statvar(purpose="P1", finance="F1"),
            # Carries sysFinance=F2 but no sysPurpose arc, so it falls
            # outside the spine-enumerated set.
            "SV_OUTSIDE": {"sysFinance": ("F2",)},
        },
        truncate=frozenset({("F1", "sysFinance")}),
        not_advancing=frozenset({("F1", "sysFinance")}),
    )
    purpose, finance = _purpose_config(), _finance_config()
    code_rows_by_system = {
        "sysPurpose": [{"dcid": "P1"}, {"dcid": "P2"}],
        "sysFinance": [{"dcid": "F1"}, {"dcid": "F2"}],
    }

    with pytest.raises(ExportRefused) as exc_info:
        enumerate_statvar_dcids(graph, code_rows_by_system, (purpose, finance), _TEST_DATASETS)
    assert "SV_OUTSIDE" in str(exc_info.value)
    assert "F2" in str(exc_info.value)
    # F1's skipped read happened and was not silently omitted.
    assert ("F1", "sysFinance", None) in graph.calls


def test_spine_coverage_plain_graph_read_error_propagates_uncaught():
    # Transport `GraphReadError` propagates. `GraphNotAdvancingError` alone is skipped.
    graph = _FakeGraph(
        forward_arcs={"SV_1": _statvar(purpose="P1", finance="F1")},
        read_error=frozenset({("F1", "sysFinance")}),
    )
    purpose, finance = _purpose_config(), _finance_config()
    code_rows_by_system = {"sysPurpose": [{"dcid": "P1"}], "sysFinance": [{"dcid": "F1"}]}

    with pytest.raises(GraphReadError) as exc_info:
        enumerate_statvar_dcids(graph, code_rows_by_system, (purpose, finance), _TEST_DATASETS)
    # Neither caught nor skipped -- the plain base type, not the
    # GraphNotAdvancingError subclass the coverage check does catch.
    assert type(exc_info.value) is GraphReadError


def test_non_universal_code_system_excluded_from_spine_and_partition_axis():
    # An empty `declared_by_every_statvar_of` excludes sysModality despite its larger count and first position.
    modality = CodeSystemConfig(
        code_system="sysModality",
        enum_dcid="SysModalityEnum",
        expected_hierarchical=False,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(),
        plain_name="modality",
    )
    purpose = _purpose_config()
    forward_arcs = {
        "SV_A": _statvar(population_type="PT1"),
        "SV_B": _statvar(population_type="PT2"),
        "SV_C": _statvar(population_type="PT1"),
        "SV_D": _statvar(population_type="PT2"),
    }
    graph = _FakeGraph(forward_arcs=forward_arcs, page_size=3)
    code_rows_by_system = {
        "sysModality": [{"dcid": "M1"}, {"dcid": "M2"}, {"dcid": "M3"}],
        "sysPurpose": [{"dcid": "P1"}],
    }

    dcids, _ = enumerate_statvar_dcids(
        graph, code_rows_by_system, (modality, purpose), _TEST_DATASETS
    )

    assert set(dcids) == set(forward_arcs)
    assert graph.calls[0] == ("P1", "sysPurpose", None)
    assert any(filters and dict(filters).get("populationType") for _, _, filters in graph.calls)
    assert all("sysModality" not in dict(filters or ()) for _, _, filters in graph.calls)


# --- GraphNotAdvancingError: the same signal as truncated, never GraphReadError ---


def test_not_advancing_leaf_partitions_same_as_truncated_leaf():
    # `GraphNotAdvancingError` on the oversized P1 read triggers the same F1/F2 split as a
    # truncated page.
    forward_arcs = {f"SV_F1_{i}": _statvar(finance="F1") for i in range(4)}
    forward_arcs |= {f"SV_F2_{i}": _statvar(finance="F2") for i in range(3)}
    graph = _FakeGraph(
        forward_arcs=forward_arcs, page_size=5, not_advancing=frozenset({("P1", "sysPurpose")})
    )
    purpose, finance = _purpose_config(), _finance_config()
    code_rows_by_system = {
        "sysPurpose": [{"dcid": "P1"}, {"dcid": "P2"}, {"dcid": "P3"}],
        "sysFinance": [{"dcid": "F1"}, {"dcid": "F2"}],
    }

    dcids, _ = enumerate_statvar_dcids(
        graph, code_rows_by_system, (purpose, finance), _TEST_DATASETS
    )

    assert set(dcids) == set(forward_arcs)
    assert ("P1", "sysPurpose", (("sysFinance", "F1"),)) in graph.calls
    assert ("P1", "sysPurpose", (("sysFinance", "F2"),)) in graph.calls


def test_plain_graph_read_error_propagates_uncaught():
    graph = _FakeGraph(
        forward_arcs={"SV_1": _statvar()},
        read_error=frozenset({("P1", "sysPurpose")}),
    )
    purpose = _purpose_config()
    code_rows_by_system = {"sysPurpose": [{"dcid": "P1"}]}

    with pytest.raises(GraphReadError) as exc_info:
        enumerate_statvar_dcids(graph, code_rows_by_system, (purpose,), _TEST_DATASETS)
    # Neither caught nor partitioned -- the plain base type, not the
    # GraphNotAdvancingError subclass the recursion does catch.
    assert type(exc_info.value) is GraphReadError


def test_not_advancing_leaf_with_no_prior_observation_raises_naming_axis():
    # The only spine read fails, so no earlier leaf or sample can seed populationType.
    graph = _FakeGraph(
        forward_arcs={"SV_1": _statvar(population_type="PT1")},
        truncate=frozenset({("P1", "sysPurpose")}),
        not_advancing=frozenset({("P1", "sysPurpose")}),
    )
    purpose = _purpose_config()
    code_rows_by_system = {"sysPurpose": [{"dcid": "P1"}]}

    with pytest.raises(ExportRefused, match=r"could not observe.*populationType"):
        enumerate_statvar_dcids(graph, code_rows_by_system, (purpose,), _TEST_DATASETS)


# --- Observed-axis pooling and the post-hoc coverage check ---


def test_pooled_observation_from_an_earlier_leaf_is_used_by_a_later_one():
    # P1's 2 rows seed PT1 and PT2. P2's 4-row read truncates at 3, all PT1, so pooled PT2
    # is needed to split and recover `SV_P2_4`.
    forward_arcs = {
        "SV_P1_1": _statvar(purpose="P1", population_type="PT1"),
        "SV_P1_2": _statvar(purpose="P1", population_type="PT2"),
        "SV_P2_1": _statvar(purpose="P2", population_type="PT1"),
        "SV_P2_2": _statvar(purpose="P2", population_type="PT1"),
        "SV_P2_3": _statvar(purpose="P2", population_type="PT1"),
        "SV_P2_4": _statvar(purpose="P2", population_type="PT2"),
    }
    graph = _FakeGraph(forward_arcs=forward_arcs, page_size=3)
    purpose = _purpose_config()
    code_rows_by_system = {"sysPurpose": [{"dcid": "P1"}, {"dcid": "P2"}]}

    dcids, observed_axis_usage = enumerate_statvar_dcids(
        graph, code_rows_by_system, (purpose,), _TEST_DATASETS
    )

    assert set(dcids) == set(forward_arcs)
    assert "SV_P2_4" in dcids
    assert observed_axis_usage == {"populationType": ("PT1", "PT2")}


def test_verify_axis_coverage_raises_on_a_value_never_partitioned_on():
    statvars = [{"dcid": "SV_X", "population_type": "PT_UNSEEN"}]
    observed_axis_usage = {"populationType": ("PT1", "PT2")}

    with pytest.raises(ExportRefused, match=r"SV_X.*PT_UNSEEN.*populationType"):
        _verify_axis_coverage(statvars, observed_axis_usage)


def test_verify_axis_coverage_passes_silently_when_every_value_was_used():
    statvars = [
        {"dcid": "SV_X", "population_type": "PT1"},
        {"dcid": "SV_Y", "population_type": "PT2"},
    ]
    observed_axis_usage = {"populationType": ("PT1", "PT2")}

    assert _verify_axis_coverage(statvars, observed_axis_usage) is None


def test_verify_axis_coverage_skips_an_axis_never_used_to_partition():
    # No leaf used this axis, so it could not exclude a row.
    statvars = [{"dcid": "SV_X", "population_type": "PT_ANYTHING"}]

    assert _verify_axis_coverage(statvars, {}) is None


# --- Undeclared constraint properties are absent, never a placeholder ---


def test_undeclared_constraint_property_is_absent_not_a_placeholder():
    graph = _two_system_graph()
    rows = export_statvars(graph, ("SV_Disbursement_Gross", "SV_Disbursement_NoNetting"))
    by_dcid = {row["dcid"]: row for row in rows}

    with_netting = by_dcid["SV_Disbursement_Gross"]
    assert with_netting["constraint_properties"]["nettingBasis"] == "Gross"

    without_netting = by_dcid["SV_Disbursement_NoNetting"]
    assert "nettingBasis" not in without_netting["constraint_properties"]
    assert without_netting["constraint_properties"] == {
        "sysHier": "SysHierChild",
        "sysFlat": "SysFlatA",
        "financialFlowType": "Disbursement",
    }


def test_declared_but_unreadable_constraint_property_raises_export_refused():
    # `nettingBasis` is declared, but its forward read has no value.
    graph = _two_system_graph()
    del graph.forward_arcs["SV_Disbursement_Gross"]["nettingBasis"]
    with pytest.raises(ExportRefused, match=r"SV_Disbursement_Gross.*'nettingBasis'.*no value"):
        export_statvars(graph, ("SV_Disbursement_Gross",))


# --- a constraint value the export refuses rather than writing as a
# plain dcid indistinguishable from a real one ---


def test_unresolved_constraint_value_raises_export_refused():
    # The arc exists but resolves to `UNRESOLVED_NODE`, so export cannot write a valid dcid.
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"]["nettingBasis"] = (UNRESOLVED_NODE,)
    with pytest.raises(
        ExportRefused, match=r"SV_Disbursement_Gross.*'nettingBasis'.*could not resolve"
    ):
        export_statvars(graph, ("SV_Disbursement_Gross",))


def test_provisional_node_typed_constraint_value_raises_export_refused():
    # `DanglingStub` resolves as a node whose only type is `ProvisionalNode`.
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"]["nettingBasis"] = ("DanglingStub",)
    graph.forward_arcs["DanglingStub"] = {"typeOf": ("ProvisionalNode",)}
    with pytest.raises(
        ExportRefused,
        match=r"SV_Disbursement_Gross.*'nettingBasis'.*'DanglingStub'.*ProvisionalNode",
    ):
        export_statvars(graph, ("SV_Disbursement_Gross",))


def test_dual_typed_provisional_node_constraint_value_is_not_refused():
    # A real type alongside `ProvisionalNode` keeps the node valid.
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"]["nettingBasis"] = ("NowRealCode",)
    graph.forward_arcs["NowRealCode"] = {"typeOf": ("ProvisionalNode", "SomeRealType")}

    rows = export_statvars(graph, ("SV_Disbursement_Gross",))

    assert rows[0]["constraint_properties"]["nettingBasis"] == "NowRealCode"


def test_provisional_node_check_runs_once_batched_across_every_row():
    # The only dangling value is on the second row.
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_NoNetting"]["nettingBasis"] = ("DanglingStub",)
    graph.forward_arcs["SV_Disbursement_NoNetting"]["constraintProperties"] = (
        "sysHier",
        "sysFlat",
        "financialFlowType",
        "nettingBasis",
    )
    graph.forward_arcs["DanglingStub"] = {"typeOf": ("ProvisionalNode",)}

    with pytest.raises(ExportRefused, match=r"SV_Disbursement_NoNetting.*ProvisionalNode"):
        export_statvars(graph, ("SV_Disbursement_Gross", "SV_Disbursement_NoNetting"))


@pytest.mark.parametrize(
    ("types", "refusal"),
    [
        pytest.param((UNRESOLVED_NODE,), "no typeOf arc", id="unresolved-only"),
        pytest.param(
            ("ProvisionalNode", UNRESOLVED_NODE), "ProvisionalNode", id="provisional-and-unresolved"
        ),
    ],
)
def test_an_unresolved_type_target_counts_as_no_type(types, refusal):
    # The batched read marks an unresolvable `typeOf` target `UNRESOLVED_NODE`; the rule
    # judges the resolved types alone, as `graph_api.schema_check` does.
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"]["nettingBasis"] = ("MarkedStub",)
    graph.forward_arcs["MarkedStub"] = {"typeOf": types}
    with pytest.raises(ExportRefused, match=rf"'MarkedStub'.*{refusal}"):
        export_statvars(graph, ("SV_Disbursement_Gross",))


def test_constraint_value_absent_from_graph_raises_export_refused():
    # The value dcid is absent from the graph, unlike a held `ProvisionalNode` stub.
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"]["nettingBasis"] = ("TrulyAbsentDcid",)
    with pytest.raises(
        ExportRefused,
        match=r"SV_Disbursement_Gross.*'nettingBasis'.*'TrulyAbsentDcid'.*holds no node",
    ):
        export_statvars(graph, ("SV_Disbursement_Gross",))


def test_constraint_value_with_no_typeof_arc_raises_export_refused():
    # The graph holds `UntypedStub`, but its node has no `typeOf` arc.
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"]["nettingBasis"] = ("UntypedStub",)
    graph.forward_arcs["UntypedStub"] = {"classificationCode": ("999",)}
    with pytest.raises(
        ExportRefused,
        match=r"SV_Disbursement_Gross.*'nettingBasis'.*'UntypedStub'.*no typeOf arc",
    ):
        export_statvars(graph, ("SV_Disbursement_Gross",))


# StatVar rows must carry their own `StatisticalVariable` type.


def test_statvar_missing_statistical_variable_type_raises_export_refused():
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"]["typeOf"] = ("SomeOtherType",)
    with pytest.raises(
        ExportRefused,
        match=r"SV_Disbursement_Gross.*typeOf arc.*'SomeOtherType'.*does not include "
        "StatisticalVariable",
    ):
        export_statvars(graph, ("SV_Disbursement_Gross",))


def test_statvar_with_no_typeof_arc_at_all_raises_export_refused():
    # The fake returns an empty type set for a node without `typeOf`.
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"]["typeOf"] = ()
    with pytest.raises(ExportRefused, match=r"SV_Disbursement_Gross.*typeOf arc.*\(\)"):
        export_statvars(graph, ("SV_Disbursement_Gross",))


def test_statvar_typed_provisional_alongside_statistical_variable_is_not_refused():
    # The real type keeps the StatVar valid alongside `ProvisionalNode`.
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"]["typeOf"] = (
        "StatisticalVariable",
        "ProvisionalNode",
    )

    rows = export_statvars(graph, ("SV_Disbursement_Gross",))

    assert rows[0]["dcid"] == "SV_Disbursement_Gross"


# Shape fields and declared constraints allow one distinct value. The read boundary collapses
# repeated identical arcs before `export_statvars` checks them.


@pytest.mark.parametrize(
    "shape_property",
    ["populationType", "measuredProperty", "statType", "measurementQualifier"],
)
def test_multi_valued_shape_field_raises_export_refused(shape_property: str):
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"][shape_property] = ("ValueA", "ValueB")
    with pytest.raises(
        ExportRefused,
        match=f"SV_Disbursement_Gross.*{shape_property!r}.*2 bound values.*'ValueA', 'ValueB'",
    ):
        export_statvars(graph, ("SV_Disbursement_Gross",))


def test_multi_valued_measurement_denominator_raises_export_refused():
    # The base fixture has no `measurementDenominator` value.
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"]["measurementDenominator"] = ("DenomA", "DenomB")
    with pytest.raises(
        ExportRefused,
        match=r"SV_Disbursement_Gross.*'measurementDenominator'.*2 bound values",
    ):
        export_statvars(graph, ("SV_Disbursement_Gross",))


def test_duplicate_identical_shape_value_is_not_refused():
    # Identical duplicate arcs collapse to one value at the read boundary.
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"]["populationType"] = (
        "FinancialFlow",
        "FinancialFlow",
    )

    rows = export_statvars(graph, ("SV_Disbursement_Gross",))

    assert rows[0]["population_type"] == "FinancialFlow"


def test_multi_valued_declared_constraint_property_raises_export_refused():
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"]["nettingBasis"] = ("Gross", "Net")
    graph.forward_arcs["Net"] = {"typeOf": ("NettingBasisEnum",)}
    with pytest.raises(
        ExportRefused,
        match=r"SV_Disbursement_Gross.*'nettingBasis'.*2 bound values.*'Gross', 'Net'",
    ):
        export_statvars(graph, ("SV_Disbursement_Gross",))


def test_duplicate_identical_declared_constraint_value_is_not_refused():
    # Duplicate-arc control for a declared constraint value.
    graph = _two_system_graph()
    graph.forward_arcs["SV_Disbursement_Gross"]["nettingBasis"] = ("Gross", "Gross")

    rows = export_statvars(graph, ("SV_Disbursement_Gross",))

    assert rows[0]["constraint_properties"]["nettingBasis"] == "Gross"


# --- Label parenthetical stripping ---


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("standard grant (CRS Finance)", "standard grant"),
        ("imputed multilateral ODA (DAC 2a aid type)", "imputed multilateral ODA"),
        ("basic sanitation", "basic sanitation"),
        ("foo (interior) bar", "foo (interior) bar"),
        ("malaria (severe)", "malaria (severe)"),
        (
            "project-type intervention (group) (CRS Modality)",
            "project-type intervention (group)",
        ),
    ],
)
def test_strip_system_suffix(name: str, expected: str):
    assert strip_system_suffix(name) == expected


def test_alternate_name_equal_to_label_is_dropped_from_synonyms():
    graph = _FakeGraph(
        forward_arcs={
            "SysHierRoot": {
                "typeOf": ("SysHierEnum",),
                "classificationCode": ("100",),
                "name": ("root sector (CRS Hier)",),
                "alternateName": ("root sector", "Root Alias"),
            },
        }
    )
    single_code_config = CodeSystemConfig(
        code_system="sysHier",
        enum_dcid="SysHierEnum",
        expected_hierarchical=False,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="hier",
    )
    _, rows = export_code_system(graph, single_code_config)
    assert rows[0]["synonyms"] == ["Root Alias"]


@pytest.mark.parametrize(
    ("dcid", "graph_short_names", "expected"),
    [
        ("CRSTypeOfFlow10", (), "ODA"),
        ("CRSTypeOfFlow10", ("graph ODA",), "graph ODA"),
        ("SysHierRoot", (), None),
    ],
)
def test_code_row_short_name_is_the_graph_arc_else_the_authored_name(
    dcid: str, graph_short_names: tuple[str, ...], expected: str | None
):
    graph = _FakeGraph(
        forward_arcs={
            dcid: {
                "typeOf": ("SysHierEnum",),
                "classificationCode": ("10",),
                "name": ("a flow (CRS Hier)",),
                "shortName": graph_short_names,
            },
        }
    )
    config = CodeSystemConfig(
        code_system="sysHier",
        enum_dcid="SysHierEnum",
        expected_hierarchical=False,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="hier",
    )
    _, rows = export_code_system(graph, config)
    assert rows[0]["short_name"] == expected


@pytest.mark.parametrize(
    ("descriptions", "expected"),
    [(("A flow of official aid.",), "A flow of official aid."), ((), None)],
)
def test_code_row_definition_is_the_graph_description(
    descriptions: tuple[str, ...], expected: str | None
):
    graph = _FakeGraph(
        forward_arcs={
            "CRSTypeOfFlow10": {
                "typeOf": ("SysHierEnum",),
                "classificationCode": ("10",),
                "name": ("a flow (CRS Hier)",),
                "description": descriptions,
            },
        }
    )
    config = CodeSystemConfig(
        code_system="sysHier",
        enum_dcid="SysHierEnum",
        expected_hierarchical=False,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="hier",
    )
    _, rows = export_code_system(graph, config)
    assert rows[0]["definition"] == expected


# --- content_hash stability ---


def test_content_hash_identical_across_runs_and_differs_on_a_row_change():
    graph = _two_system_graph()
    first = export_index(
        graph,
        party_reader=graph,
        coverage=_covered(graph),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=(),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )
    later = export_index(
        graph,
        party_reader=graph,
        coverage=_covered(graph),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=(),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )
    assert later == first

    changed_graph = _two_system_graph()
    changed_graph.forward_arcs["SysHierRoot"]["alternateName"] = ("Root Sector", "Extra Alias")
    changed = export_index(
        changed_graph,
        party_reader=changed_graph,
        coverage=_covered(changed_graph),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=(),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )
    assert changed["stamp"]["content_hash"] != first["stamp"]["content_hash"]


# --- A dcid enumerated but unfetchable ---


def test_dcid_enumerated_via_reverse_arc_but_missing_from_forward_read_raises():
    graph = _two_system_graph()
    # The reverse read finds `DanglingGhostDcid`, but the forward graph has no node for it.
    with pytest.raises(ExportRefused, match="holds no node for DanglingGhostDcid"):
        export_statvars(graph, ("SV_Disbursement_Gross", "DanglingGhostDcid"))


# --- Measure axis values ---

_MEASURE_AXES_FOR_TEST = (
    MeasureAxis(
        axis="populationType",
        kind="shape",
        role="free",
        prefer=("FinancialFlow", "FinancialObligation"),
    ),
    MeasureAxis(axis="measuredProperty", kind="shape", role="basis", prefer=("amount",)),
    MeasureAxis(
        axis="measurementQualifier", kind="shape", role="free", prefer=("Nominal", "RealValue")
    ),
    MeasureAxis(
        axis="financialFlowType",
        kind="constraint",
        role="free",
        prefer=("Disbursement",),
        label="flow type",
    ),
    MeasureAxis(
        axis="financialObligationType", kind="constraint", role="free", prefer=("Commitment",)
    ),
    MeasureAxis(axis="nettingBasis", kind="constraint", role="free", prefer=("Gross", "Net")),
)

# The commitments label covers both rows, which differ only by qualifier. The disbursement label
# covers the row without `nettingBasis`; the gross label covers the other.
_MEASURE_PARTITION_LABELS_FOR_TEST = (
    MeasurePartitionLabel(
        axis_values=(
            ("financialObligationType", "Commitment"),
            ("measuredProperty", "amount"),
            ("populationType", "FinancialObligation"),
        ),
        label="commitments",
    ),
    MeasurePartitionLabel(
        axis_values=(
            ("financialFlowType", "Disbursement"),
            ("measuredProperty", "amount"),
            ("populationType", "FinancialFlow"),
        ),
        label="disbursements",
    ),
    MeasurePartitionLabel(
        axis_values=(
            ("financialFlowType", "Disbursement"),
            ("measuredProperty", "amount"),
            ("nettingBasis", "Gross"),
            ("populationType", "FinancialFlow"),
        ),
        label="gross alpha disbursements",
        named_values=(("sysFlat", "SysFlatA"),),
        definition="The total amount released before any repayments are subtracted.",
    ),
)
_MEASURE_NOUNS_FOR_TEST = (
    MeasurePartitionLabel(
        axis_values=(("populationType", "EconomicProduction"), ("measuredProperty", "valueAdded")),
        label="GDP",
        also_called=("gross domestic product",),
    ),
)


_GROSS_DEFINITION = "An amount counted in full, with nothing offset."


def _measure_label_nodes(*, include_net: bool = True) -> dict[str, dict[str, tuple[str, ...]]]:
    """Add labels to observed measure values; these values have no code-system arcs.

    `include_net=False` omits `Net`, which no fixture StatVar observes.
    """
    nodes: dict[str, dict[str, tuple[str, ...]]] = {
        "FinancialFlow": {"name": ("financial flow",)},
        "FinancialObligation": {"name": ("financial obligation",)},
        "amount": {"name": ("amount",)},
        "Nominal": {"name": ("Nominal",)},
        "RealValue": {"name": ("RealValue",)},
        "InflationAdjusted": {"name": ("InflationAdjusted",)},
        "PurchasingPowerParity": {"name": ("PurchasingPowerParity",)},
        "Disbursement": {"name": ("disbursement",)},
        "Gross": {"name": ("gross",), "description": (_GROSS_DEFINITION,)},
        "Commitment": {"name": ("commitment",)},
    }
    if include_net:
        nodes["Net"] = {"name": ("net",), "alternateName": ("net", "settlement basis")}
    return nodes


def _two_system_graph_with_measure_labels(*, include_net: bool = True) -> _FakeGraph:
    """Add labels per node while preserving constraint values' `typeOf` arcs. SysFlatA, the
    value the gross label names, reads "alpha", a word of that label."""
    graph = _two_system_graph()
    for dcid, arcs in _measure_label_nodes(include_net=include_net).items():
        graph.forward_arcs[dcid] = graph.forward_arcs.get(dcid, {}) | arcs
    graph.forward_arcs["SysFlatA"]["alternateName"] = ("alpha",)
    return graph


def test_export_measure_values_reads_only_the_values_statvars_observe():
    graph = _two_system_graph_with_measure_labels()
    statvar_dcids = (
        "SV_Disbursement_Gross",
        "SV_Disbursement_NoNetting",
        "SV_Commitment_Obligation",
        "SV_Commitment_NoFlow",
    )
    statvars = export_statvars(graph, statvar_dcids)

    rows = export_measure_values(graph, statvars, _MEASURE_AXES_FOR_TEST, declared={})
    by_axis: dict[str, set[str]] = {}
    for row in rows:
        by_axis.setdefault(row["axis"], set()).add(row["dcid"])

    assert by_axis == {
        "populationType": {"FinancialFlow", "FinancialObligation"},
        "measuredProperty": {"amount"},
        "measurementQualifier": {"Nominal", "RealValue"},
        "financialFlowType": {"Disbursement"},
        "financialObligationType": {"Commitment"},
        # No StatVar observes `nettingBasis: Net`.
        "nettingBasis": {"Gross"},
    }


def test_export_measure_values_carries_stripped_label_and_synonyms():
    graph = _two_system_graph_with_measure_labels()
    statvar_dcids = ("SV_Disbursement_Gross",)
    statvars = export_statvars(graph, statvar_dcids)

    rows = export_measure_values(graph, statvars, _MEASURE_AXES_FOR_TEST)
    by_dcid = {row["dcid"]: row for row in rows}

    gross = by_dcid["Gross"]
    assert gross["label"] == "gross"
    assert gross["synonyms"] == []
    assert gross["short_name"] is None
    assert gross["definition"] == _GROSS_DEFINITION
    assert by_dcid["Disbursement"]["definition"] is None


def test_export_measure_values_stamps_matchable_from_the_authored_table():
    graph = _two_system_graph_with_measure_labels()
    statvar_dcids = ("SV_Disbursement_Gross",)
    statvars = export_statvars(graph, statvar_dcids)

    rows = export_measure_values(graph, statvars, _MEASURE_AXES_FOR_TEST)
    by_dcid = {row["dcid"]: row for row in rows}

    # `MEASURE_VALUE_TEXT` marks `amount` unmatchable; other observed values are matchable.
    assert by_dcid["amount"]["matchable"] is False
    assert by_dcid["Gross"]["matchable"] is True
    assert by_dcid["Nominal"]["matchable"] is True


def test_export_measure_values_never_reads_a_value_no_statvar_carries():
    # The graph has no `Net` node, and no StatVar observes that value.
    graph = _two_system_graph_with_measure_labels(include_net=False)
    statvar_dcids = (
        "SV_Disbursement_Gross",
        "SV_Disbursement_NoNetting",
        "SV_Commitment_Obligation",
        "SV_Commitment_NoFlow",
    )
    statvars = export_statvars(graph, statvar_dcids)

    rows = export_measure_values(graph, statvars, _MEASURE_AXES_FOR_TEST)
    netting_values = {row["dcid"] for row in rows if row["axis"] == "nettingBasis"}
    assert netting_values == {"Gross"}


def test_export_measure_values_exports_declared_price_bases_no_statvar_carries():
    # No fixture StatVar carries PPP or InflationAdjusted. The declared values are exported
    # anyway, with InflationAdjusted filed under RealValue's reading.
    graph = _two_system_graph_with_measure_labels()
    statvars = export_statvars(graph, ("SV_Disbursement_Gross",))

    rows = export_measure_values(graph, statvars, _MEASURE_AXES_FOR_TEST)
    by_dcid = {row["dcid"]: row for row in rows if row["axis"] == "measurementQualifier"}

    assert by_dcid.keys() >= {"InflationAdjusted", "PurchasingPowerParity", "RealValue"}
    assert by_dcid["InflationAdjusted"]["same_reading_as"] == "RealValue"
    assert by_dcid["RealValue"]["same_reading_as"] is None
    assert "PPP" in by_dcid["PurchasingPowerParity"]["synonyms"]


def test_an_export_whose_alias_names_an_unexported_canonical_value_does_not_load(
    monkeypatch: pytest.MonkeyPatch,
):
    graph = _two_system_graph_with_measure_labels()
    monkeypatch.setitem(
        MEASURE_VALUE_TEXT,
        "Gross",
        MeasureValueText(same_reading_as="NotAMeasureValue"),
    )
    document = export_index(
        graph,
        party_reader=graph,
        coverage=_covered(graph),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=_MEASURE_AXES_FOR_TEST,
        measure_partition_labels=_MEASURE_PARTITION_LABELS_FOR_TEST,
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )

    with pytest.raises(IndexFormatError, match="NotAMeasureValue"):
        parse_measure_axes(document)


def test_export_measure_values_raises_on_a_value_with_no_name_arc():
    graph = _two_system_graph_with_measure_labels()
    del graph.forward_arcs["Gross"]["name"]
    statvars = export_statvars(graph, ("SV_Disbursement_Gross",))

    with pytest.raises(ExportRefused, match="Gross carries no name arc"):
        export_measure_values(graph, statvars, _MEASURE_AXES_FOR_TEST)


def test_export_measure_values_raises_on_a_dcid_the_graph_holds_no_node_for():
    # `amount` is a measuredProperty value, not a constraint value.
    # Removing its node reaches this check before constraint-type validation.
    graph = _two_system_graph_with_measure_labels()
    del graph.forward_arcs["amount"]
    statvars = export_statvars(graph, ("SV_Disbursement_Gross",))

    with pytest.raises(ExportRefused, match="no node for it"):
        export_measure_values(graph, statvars, _MEASURE_AXES_FOR_TEST)


def test_export_index_empty_measure_axes_exports_no_measure_values():
    # Empty `measure_axes` skips measure reads, even when the graph has no measure-value nodes.
    graph = _two_system_graph()
    document = export_index(
        graph,
        party_reader=graph,
        coverage=_covered(graph),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=(),
        measure_partition_labels=(),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )
    assert document["measure_axes"] == []
    assert document["measure_values"] == []
    assert document["measure_partition_labels"] == []


def test_export_index_wires_measure_axes_into_the_document(tmp_path):
    graph = _two_system_graph_with_measure_labels()
    document = export_index(
        graph,
        party_reader=graph,
        coverage=_covered(graph),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=_MEASURE_AXES_FOR_TEST,
        measure_partition_labels=_MEASURE_PARTITION_LABELS_FOR_TEST,
        measure_nouns=_MEASURE_NOUNS_FOR_TEST,
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )

    assert document["measure_axes"] == [
        {
            "axis": "populationType",
            "kind": "shape",
            "role": "free",
            "prefer": ["FinancialFlow", "FinancialObligation"],
            "label": None,
        },
        {
            "axis": "measuredProperty",
            "kind": "shape",
            "role": "basis",
            "prefer": ["amount"],
            "label": None,
        },
        {
            "axis": "measurementQualifier",
            "kind": "shape",
            "role": "free",
            "prefer": ["Nominal", "RealValue"],
            "label": None,
        },
        {
            "axis": "financialFlowType",
            "kind": "constraint",
            "role": "free",
            "prefer": ["Disbursement"],
            "label": "flow type",
        },
        {
            "axis": "financialObligationType",
            "kind": "constraint",
            "role": "free",
            "prefer": ["Commitment"],
            "label": None,
        },
        {
            "axis": "nettingBasis",
            "kind": "constraint",
            "role": "free",
            "prefer": ["Gross", "Net"],
            "label": None,
        },
    ]
    assert parse_measure_axes(document).axes == _MEASURE_AXES_FOR_TEST
    assert {row["dcid"] for row in document["measure_values"]} >= {"FinancialFlow", "Gross"}
    assert document["measure_partition_labels"] == [
        {
            "axis_values": [
                ["financialObligationType", "Commitment"],
                ["measuredProperty", "amount"],
                ["populationType", "FinancialObligation"],
            ],
            "label": "commitments",
            "named_values": [],
            "definition": None,
            "also_called": [],
        },
        {
            "axis_values": [
                ["financialFlowType", "Disbursement"],
                ["measuredProperty", "amount"],
                ["populationType", "FinancialFlow"],
            ],
            "label": "disbursements",
            "named_values": [],
            "definition": None,
            "also_called": [],
        },
        {
            "axis_values": [
                ["financialFlowType", "Disbursement"],
                ["measuredProperty", "amount"],
                ["nettingBasis", "Gross"],
                ["populationType", "FinancialFlow"],
            ],
            "label": "gross alpha disbursements",
            "named_values": [["sysFlat", "SysFlatA"]],
            "definition": "The total amount released before any repayments are subtracted.",
            "also_called": [],
        },
    ]
    assert document["measure_nouns"] == [
        {
            "axis_values": [
                ["populationType", "EconomicProduction"],
                ["measuredProperty", "valueAdded"],
            ],
            "label": "GDP",
            "named_values": [],
            "definition": None,
            "also_called": ["gross domestic product"],
        }
    ]
    # The loader reads both blocks back into the authored values.
    path = tmp_path / "index.json"
    path.write_text(json.dumps(document))
    measure_index = load_measure_axes(path)
    assert measure_index.partition_labels == _MEASURE_PARTITION_LABELS_FOR_TEST
    assert measure_index.nouns == _MEASURE_NOUNS_FOR_TEST
    assert {row.dcid: row.definition for row in measure_index.values}["Gross"] == (
        _GROSS_DEFINITION
    )


def test_export_strips_the_measure_words_a_code_synonym_would_take():
    """The matcher reads a code text whole before a measure word inside it, so "Gross alpha"
    on a code would leave "gross" unread as the netting basis. The synonym keeps its other
    words. Every SysFlatA series is a disbursement, so "disbursements" stays on it, and every
    SysFlatB series a commitment, so "gross disbursement" has no words left there. `Net` is
    no exported value here, so "net alpha" stays. A query reads "alpha: gross" whatever its
    separators, so it loses "gross", and its remainder "alpha" is already there."""
    graph = _two_system_graph_with_measure_labels()
    graph.forward_arcs["SysFlatA"]["alternateName"] = (
        "Gross alpha",
        "alpha disbursements",
        "Gross alpha disbursements",
        "net alpha",
        "alpha: gross",
        "engrossed alpha",
    )
    graph.forward_arcs["SysFlatB"]["name"] = ("gross beta (CRS Flat)",)
    graph.forward_arcs["SysFlatB"]["alternateName"] = ("gross disbursement",)

    blocks = export_graph_blocks(
        graph,
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=_MEASURE_AXES_FOR_TEST,
        measure_partition_labels=_MEASURE_PARTITION_LABELS_FOR_TEST,
        measure_nouns=_MEASURE_NOUNS_FOR_TEST,
        datasets=_TEST_DATASETS,
    )
    by_dcid = {row["dcid"]: row for row in blocks["codes"]}

    assert by_dcid["SysFlatA"]["synonyms"] == [
        "alpha",
        "alpha disbursements",
        "engrossed alpha",
        "net alpha",
    ]
    assert by_dcid["SysFlatB"]["label"] == "gross beta"
    assert by_dcid["SysFlatB"]["synonyms"] == []


def test_content_hash_moves_when_only_measure_axes_change():
    # Changing only `measure_axes` changes the content hash.
    graph = _two_system_graph_with_measure_labels()
    with_axes = export_index(
        graph,
        party_reader=graph,
        coverage=_covered(graph),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=_MEASURE_AXES_FOR_TEST,
        measure_partition_labels=_MEASURE_PARTITION_LABELS_FOR_TEST,
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )
    without_axes = export_index(
        graph,
        party_reader=graph,
        coverage=_covered(graph),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=(),
        measure_partition_labels=_MEASURE_PARTITION_LABELS_FOR_TEST,
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )
    assert with_axes["stamp"]["content_hash"] != without_axes["stamp"]["content_hash"]


# --- The measure-partition-label guard ---

_GUARD_AXES = (
    MeasureAxis(
        axis="financialFlowType", kind="constraint", role="basis", prefer=("Disbursement",)
    ),
    MeasureAxis(axis="nettingBasis", kind="constraint", role="free", prefer=("Gross", "Net")),
)


def _guard_row(*, financial_flow_type: str | None = None, netting_basis: str | None = None) -> dict:
    constraint_properties = {}
    if financial_flow_type is not None:
        constraint_properties["financialFlowType"] = financial_flow_type
    if netting_basis is not None:
        constraint_properties["nettingBasis"] = netting_basis
    return {"dcid": "SV_X", "constraint_properties": constraint_properties}


def test_guard_refuses_when_an_exhibited_partition_matches_no_authored_label():
    rows = [_guard_row(financial_flow_type="Disbursement", netting_basis="Gross")]
    labels = (
        MeasurePartitionLabel(axis_values=(("nettingBasis", "Net"),), label="net disbursements"),
    )

    with pytest.raises(ExportRefused, match="Disbursement") as exc_info:
        _verify_measure_partition_labels(rows, _GUARD_AXES, labels)
    assert "Gross" in str(exc_info.value)


def test_guard_refuses_when_two_labels_tie_on_an_exhibited_partition():
    rows = [_guard_row(financial_flow_type="Disbursement", netting_basis="Gross")]
    labels = (
        MeasurePartitionLabel(
            axis_values=(("financialFlowType", "Disbursement"),), label="disbursements"
        ),
        MeasurePartitionLabel(axis_values=(("nettingBasis", "Gross"),), label="gross"),
    )

    with pytest.raises(ExportRefused, match="Disbursement"):
        _verify_measure_partition_labels(rows, _GUARD_AXES, labels)


def test_guard_passes_when_every_exhibited_partition_has_exactly_one_label():
    rows = [
        _guard_row(financial_flow_type="Disbursement", netting_basis="Gross"),
        _guard_row(financial_flow_type="Disbursement", netting_basis="Net"),
    ]
    labels = (
        MeasurePartitionLabel(
            axis_values=(("financialFlowType", "Disbursement"), ("nettingBasis", "Gross")),
            label="gross disbursements",
        ),
        MeasurePartitionLabel(
            axis_values=(("financialFlowType", "Disbursement"), ("nettingBasis", "Net")),
            label="net disbursements",
        ),
    )

    _verify_measure_partition_labels(rows, _GUARD_AXES, labels)  # raises nothing


def test_guard_drops_a_none_valued_axis_before_matching_rather_than_refusing_on_it_alone():
    # nettingBasis is one of _GUARD_AXES but this row declares no value for
    # it at all -- the guard must not refuse just because that axis pair is
    # absent, only because the pairs the row does carry go unlabelled.
    rows = [_guard_row(financial_flow_type="Disbursement")]
    labels = (
        MeasurePartitionLabel(
            axis_values=(("financialFlowType", "Disbursement"),), label="disbursements"
        ),
    )

    _verify_measure_partition_labels(rows, _GUARD_AXES, labels)  # raises nothing


def test_guard_names_every_offending_partition_not_just_the_first():
    rows = [
        _guard_row(financial_flow_type="Disbursement", netting_basis="Gross"),
        _guard_row(financial_flow_type="Disbursement", netting_basis="Net"),
    ]

    with pytest.raises(ExportRefused) as exc_info:
        _verify_measure_partition_labels(rows, _GUARD_AXES, labels=())
    message = str(exc_info.value)
    assert "Gross" in message
    assert "Net" in message


@pytest.mark.parametrize(
    ("netting_basis", "refused"),
    [("Net", False), ("Gross", False), ("Unlisted", True)],
    ids=["preferred-net", "preferred-gross", "outside-prefer"],
)
def test_constraint_axis_values_must_appear_in_the_axis_prefer_list(netting_basis, refused):
    rows = [_guard_row(financial_flow_type="Disbursement", netting_basis=netting_basis)]

    if not refused:
        _verify_constraint_axis_values_preferred(rows, _GUARD_AXES)  # raises nothing
        return
    with pytest.raises(ExportRefused, match="Unlisted") as exc_info:
        _verify_constraint_axis_values_preferred(rows, _GUARD_AXES)
    assert "nettingBasis" in str(exc_info.value)


def test_guard_is_a_noop_when_no_measure_axes_are_declared():
    rows = [_guard_row(financial_flow_type="Disbursement", netting_basis="Gross")]

    _verify_measure_partition_labels(rows, axes=(), labels=())  # raises nothing


def test_export_index_refuses_when_the_guard_fails():
    graph = _two_system_graph_with_measure_labels()

    with pytest.raises(ExportRefused, match="resolve to no single authored label"):
        export_index(
            graph,
            party_reader=graph,
            coverage=_covered(graph),
            datasets=_TEST_DATASETS,
            partly_stated_values=(),
            graph_endpoint="https://fake.example",
            code_systems=(_HIERARCHICAL, _FLAT),
            measure_axes=_MEASURE_AXES_FOR_TEST,
            measure_partition_labels=(),
            total_groups={},
            whole_totals={},
            whole_total_sets=(),
            party_kind_overrides={},
        )


def test_committed_fixture_index_passes_the_measure_partition_label_guard():
    source = INDEX_FIXTURE
    payload = json.loads(gzip.decompress(source.read_bytes()))
    measure_index = load_measure_axes(source)

    _verify_measure_partition_labels(
        payload["statvars"], measure_index.axes, measure_index.partition_labels
    )  # raises nothing
    _verify_measure_nouns(payload["statvars"], measure_index.nouns)  # raises nothing
    _verify_measure_label_named_values(
        payload["statvars"], payload["codes"], measure_index.axes, measure_index.partition_labels
    )  # raises nothing


def test_a_statvar_row_matching_a_measure_noun_aborts_the_export():
    """A row under a partition label that a noun also names would read two nouns."""
    row = {
        "dcid": "sv_gdp",
        "population_type": "EconomicProduction",
        "measured_property": "valueAdded",
        "stat_type": "measuredValue",
        "constraint_properties": {},
    }
    with pytest.raises(ExportRefused, match="sv_gdp"):
        _verify_measure_nouns([row], _MEASURE_NOUNS_FOR_TEST)
    _verify_measure_nouns([{**row, "population_type": "FinancialFlow"}], _MEASURE_NOUNS_FOR_TEST)


@pytest.mark.parametrize(
    "named_value",
    [
        pytest.param(("sysFlatt", "SysFlatA"), id="misspelt-property"),
        pytest.param(("sysFlat", "SysFlatC"), id="unexported-code"),
        pytest.param(("sysFlat", "SysFlatB"), id="no-row-under-the-partition"),
    ],
)
def test_a_measure_label_named_value_no_partition_row_carries_aborts_the_export(named_value):
    """A named value must be an exported code that a row under the label's partition
    carries; a typo would silence nothing."""
    row = {
        "dcid": "sv_gross",
        "population_type": "FinancialFlow",
        "measured_property": "amount",
        "stat_type": "measuredValue",
        "measurement_qualifier": "Nominal",
        "constraint_properties": {
            "financialFlowType": "Disbursement",
            "nettingBasis": "Gross",
            "sysFlat": "SysFlatA",
        },
    }
    codes = [
        {
            "dcid": "SysFlatA",
            "code_system": "sysFlat",
            "label": "flat alpha",
            "synonyms": ["alpha"],
        },
        {"dcid": "SysFlatB", "code_system": "sysFlat", "label": "flat beta", "synonyms": []},
    ]
    (label,) = [
        label
        for label in _MEASURE_PARTITION_LABELS_FOR_TEST
        if label.label == "gross alpha disbursements"
    ]
    _verify_measure_label_named_values([row], codes, _MEASURE_AXES_FOR_TEST, [label])
    wrong = dataclasses.replace(label, named_values=(named_value,))
    with pytest.raises(ExportRefused, match=named_value[1]):
        _verify_measure_label_named_values([row], codes, _MEASURE_AXES_FOR_TEST, [wrong])


def test_a_row_reading_a_label_that_names_none_of_its_codes_aborts_until_a_code_keyed_label_covers_it():
    """A row whose partition label names a code it does not hold would read that code in its
    heading. A label keyed on a code the row holds, at the code or below it, names it."""
    row = {
        "dcid": "sv_objective_part",
        "population_type": "FinancialFlow",
        "measured_property": "amount",
        "stat_type": "measuredValue",
        "measurement_qualifier": "Nominal",
        "constraint_properties": {
            "financialFlowType": "Disbursement",
            "nettingBasis": "Gross",
            "objective": "ObjectivePart",
        },
    }
    named_row = {
        **row,
        "dcid": "sv_flat",
        "constraint_properties": {**row["constraint_properties"], "sysFlat": "SysFlatA"},
    }
    del named_row["constraint_properties"]["objective"]
    codes = [
        {
            "dcid": "SysFlatA",
            "code_system": "sysFlat",
            "label": "flat alpha",
            "synonyms": ["alpha"],
            "parent": None,
        },
        {
            "dcid": "ObjectiveTotal",
            "code_system": "objective",
            "label": "objective total",
            "synonyms": ["objective"],
            "parent": None,
        },
        {
            "dcid": "ObjectivePart",
            "code_system": "objective",
            "label": "objective part",
            "synonyms": [],
            "parent": "ObjectiveTotal",
        },
    ]
    (gross,) = [
        label
        for label in _MEASURE_PARTITION_LABELS_FOR_TEST
        if label.label == "gross alpha disbursements"
    ]
    naming = dataclasses.replace(gross, named_values=(("sysFlat", "SysFlatA"),))
    with pytest.raises(ExportRefused, match="sv_objective_part"):
        _verify_measure_label_named_values(
            [row, named_row], codes, _MEASURE_AXES_FOR_TEST, [naming]
        )
    keyed = dataclasses.replace(
        gross,
        label="objective gross disbursements",
        codes=(("objective", "ObjectiveTotal"),),
        named_values=(("objective", "ObjectiveTotal"),),
    )
    _verify_measure_label_named_values(
        [row, named_row], codes, _MEASURE_AXES_FOR_TEST, [naming, keyed]
    )


@pytest.mark.parametrize(
    "synonyms",
    [
        pytest.param(["alpha flow"], id="synonym-with-a-word-outside-the-label"),
        pytest.param([], id="no-synonym"),
    ],
)
def test_a_measure_label_named_value_no_query_text_reads_aborts_the_export(synonyms):
    """A heading drops a named value as the measure label's noun, so a query using that noun
    must read the value: one of the value's texts must lie inside the label. The climate
    total's graph name, "climate change policy objective", lies inside none of the climate
    labels."""
    row = {
        "dcid": "sv_gross",
        "population_type": "FinancialFlow",
        "measured_property": "amount",
        "stat_type": "measuredValue",
        "measurement_qualifier": "Nominal",
        "constraint_properties": {
            "financialFlowType": "Disbursement",
            "nettingBasis": "Gross",
            "sysFlat": "SysFlatA",
        },
    }
    code = {"dcid": "SysFlatA", "code_system": "sysFlat", "label": "flat alpha"}
    labels = [
        label
        for label in _MEASURE_PARTITION_LABELS_FOR_TEST
        if label.label == "gross alpha disbursements"
    ]
    _verify_measure_label_named_values(
        [row], [code | {"synonyms": ["alpha"]}], _MEASURE_AXES_FOR_TEST, labels
    )
    with pytest.raises(ExportRefused, match=r"no label or synonym.*SysFlatA"):
        _verify_measure_label_named_values(
            [row], [code | {"synonyms": synonyms}], _MEASURE_AXES_FOR_TEST, labels
        )


# --- plain_name and enum_dcid flow from the code-system table into the declaration row ---


def test_export_index_stamps_plain_name_and_enum_dcid_from_the_code_system_table():
    # The configured names are `hier` and `flat`.
    graph = _two_system_graph()
    document = export_index(
        graph,
        party_reader=graph,
        coverage=_covered(graph),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=(),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )
    by_system = {row["code_system"]: row for row in document["declarations"]}
    assert by_system["sysHier"]["plain_name"] == _HIERARCHICAL.plain_name
    assert by_system["sysFlat"]["plain_name"] == _FLAT.plain_name
    assert by_system["sysHier"]["enum_dcid"] == "SysHierEnum"
    assert {
        code_system: declaration.enum_dcid
        for code_system, declaration in parse_index(document).declarations.items()
    } == {"sysHier": "SysHierEnum", "sysFlat": "SysFlatEnum"}


# --- CodeSystemDeclaration.defaults ---

_HIERARCHICAL_WITH_DEFAULT = CodeSystemConfig(
    code_system="sysHier",
    enum_dcid="SysHierEnum",
    expected_hierarchical=True,
    disjoint_from_children=True,
    summable=True,
    absent_reading="not_declared",
    declared_by_every_statvar_of=(_TEST_PROVENANCE,),
    plain_name="hier",
    defaults=(DeclaredDefault(code="SysHierChild", when_bound_under=("SysFlatA",)),),
)


def test_export_index_stamps_a_declared_default_and_it_round_trips(tmp_path: Path):
    graph = _two_system_graph()
    document = export_index(
        graph,
        party_reader=graph,
        coverage=_covered(graph),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL_WITH_DEFAULT, _FLAT),
        measure_axes=(),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )
    by_system = {row["code_system"]: row for row in document["declarations"]}
    assert by_system["sysHier"]["defaults"] == [
        {
            "code": "SysHierChild",
            "when_bound_under": ["SysFlatA"],
            "when_named": [],
            "when_open": False,
            "note": None,
        }
    ]
    # A system with no configured default stamps an empty list, not a missing key.
    assert by_system["sysFlat"]["defaults"] == []

    out = tmp_path / "with_default.json"
    out.write_text(json.dumps(document))
    index = load_index(out)
    (default,) = index.declarations["sysHier"].defaults
    assert default.code == "SysHierChild"
    assert default.when_bound_under == ("SysFlatA",)
    assert default.when_named == ()
    assert index.declarations["sysFlat"].defaults == ()


_HIERARCHICAL_WITH_NAMED_DEFAULT = CodeSystemConfig(
    code_system="sysHier",
    enum_dcid="SysHierEnum",
    expected_hierarchical=True,
    disjoint_from_children=True,
    summable=True,
    absent_reading="not_declared",
    declared_by_every_statvar_of=(_TEST_PROVENANCE,),
    plain_name="hier",
    defaults=(
        DeclaredDefault(code="SysHierChild", when_bound_under=("SysFlatA",), when_named=("aid",)),
    ),
)


def test_export_index_stamps_when_named_and_it_round_trips(tmp_path: Path):
    graph = _two_system_graph()
    document = export_index(
        graph,
        party_reader=graph,
        coverage=_covered(graph),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        graph_endpoint="https://fake.example",
        code_systems=(_HIERARCHICAL_WITH_NAMED_DEFAULT, _FLAT),
        measure_axes=(),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )
    by_system = {row["code_system"]: row for row in document["declarations"]}
    assert by_system["sysHier"]["defaults"][0]["when_named"] == ["aid"]

    out = tmp_path / "with_named_default.json"
    out.write_text(json.dumps(document))
    index = load_index(out)
    assert index.declarations["sysHier"].defaults[0].when_named == ("aid",)


def test_export_index_refuses_a_declared_default_when_named_entry_that_is_not_lowercase():
    graph = _two_system_graph()
    wrong = CodeSystemConfig(
        code_system="sysHier",
        enum_dcid="SysHierEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="hier",
        defaults=(
            DeclaredDefault(
                code="SysHierChild", when_bound_under=("SysFlatA",), when_named=("Aid",)
            ),
        ),
    )

    with pytest.raises(ExportRefused, match="when_named entry 'Aid' must be a non-empty lowercase"):
        export_index(
            graph,
            party_reader=graph,
            coverage=_covered(graph),
            datasets=_TEST_DATASETS,
            partly_stated_values=(),
            graph_endpoint="https://fake.example",
            code_systems=(wrong, _FLAT),
            measure_axes=(),
            total_groups={},
            whole_totals={},
            whole_total_sets=(),
            party_kind_overrides={},
        )


def test_export_index_refuses_a_declared_default_when_named_entry_that_is_empty():
    graph = _two_system_graph()
    wrong = CodeSystemConfig(
        code_system="sysHier",
        enum_dcid="SysHierEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="hier",
        defaults=(
            DeclaredDefault(code="SysHierChild", when_bound_under=("SysFlatA",), when_named=("",)),
        ),
    )

    with pytest.raises(ExportRefused, match="when_named entry '' must be a non-empty lowercase"):
        export_index(
            graph,
            party_reader=graph,
            coverage=_covered(graph),
            datasets=_TEST_DATASETS,
            partly_stated_values=(),
            graph_endpoint="https://fake.example",
            code_systems=(wrong, _FLAT),
            measure_axes=(),
            total_groups={},
            whole_totals={},
            whole_total_sets=(),
            party_kind_overrides={},
        )


def test_export_index_refuses_a_declared_default_when_named_entry_that_is_null():
    # The validator returns an index so a null entry remains distinguishable from no error.
    graph = _two_system_graph()
    wrong = CodeSystemConfig(
        code_system="sysHier",
        enum_dcid="SysHierEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="hier",
        defaults=(
            DeclaredDefault(
                code="SysHierChild",
                when_bound_under=("SysFlatA",),
                when_named=(None,),  # type: ignore[arg-type]
            ),
        ),
    )

    with pytest.raises(ExportRefused, match="when_named entry None must be a non-empty lowercase"):
        export_index(
            graph,
            party_reader=graph,
            coverage=_covered(graph),
            datasets=_TEST_DATASETS,
            partly_stated_values=(),
            graph_endpoint="https://fake.example",
            code_systems=(wrong, _FLAT),
            measure_axes=(),
            total_groups={},
            whole_totals={},
            whole_total_sets=(),
            party_kind_overrides={},
        )


def test_export_index_refuses_a_declared_default_code_outside_its_own_system():
    graph = _two_system_graph()
    wrong = CodeSystemConfig(
        code_system="sysHier",
        enum_dcid="SysHierEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="hier",
        # `SysFlatA` belongs to `sysFlat`.
        defaults=(DeclaredDefault(code="SysFlatA", when_bound_under=("SysFlatA",)),),
    )

    with pytest.raises(ExportRefused, match="declared default code 'SysFlatA' is not a row"):
        export_index(
            graph,
            party_reader=graph,
            coverage=_covered(graph),
            datasets=_TEST_DATASETS,
            partly_stated_values=(),
            graph_endpoint="https://fake.example",
            code_systems=(wrong, _FLAT),
            measure_axes=(),
            total_groups={},
            whole_totals={},
            whole_total_sets=(),
            party_kind_overrides={},
        )


def test_export_index_refuses_a_declared_default_scoped_under_an_unknown_dcid():
    graph = _two_system_graph()
    wrong = CodeSystemConfig(
        code_system="sysHier",
        enum_dcid="SysHierEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="hier",
        defaults=(DeclaredDefault(code="SysHierChild", when_bound_under=("NotARealDcid",)),),
    )

    with pytest.raises(ExportRefused, match=r"NotARealDcid.*not a row of any exported code system"):
        export_index(
            graph,
            party_reader=graph,
            coverage=_covered(graph),
            datasets=_TEST_DATASETS,
            partly_stated_values=(),
            graph_endpoint="https://fake.example",
            code_systems=(wrong, _FLAT),
            measure_axes=(),
            total_groups={},
            whole_totals={},
            whole_total_sets=(),
            party_kind_overrides={},
        )


def test_export_index_refuses_a_declared_default_scoped_under_its_own_code_system():
    graph = _two_system_graph()
    wrong = CodeSystemConfig(
        code_system="sysHier",
        enum_dcid="SysHierEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_TEST_PROVENANCE,),
        plain_name="hier",
        # `SysHierRoot` belongs to the default's own system.
        defaults=(DeclaredDefault(code="SysHierChild", when_bound_under=("SysHierRoot",)),),
    )

    with pytest.raises(ExportRefused, match="belongs to its own code system"):
        export_index(
            graph,
            party_reader=graph,
            coverage=_covered(graph),
            datasets=_TEST_DATASETS,
            partly_stated_values=(),
            graph_endpoint="https://fake.example",
            code_systems=(wrong, _FLAT),
            measure_axes=(),
            total_groups={},
            whole_totals={},
            whole_total_sets=(),
            party_kind_overrides={},
        )


def test_validate_declared_defaults_accepts_no_defaults_configured():
    code_rows_by_system = {"sysHier": [{"dcid": "SysHierRoot"}], "sysFlat": [{"dcid": "SysFlatA"}]}
    _validate_declared_defaults((_HIERARCHICAL, _FLAT), code_rows_by_system)  # raises nothing


# --- Datasets, the coverage join, and per-dataset enumeration ---

_OPT_IN_PROVENANCE = "provenance/OptInDataset"
_OPT_IN = DatasetDeclaration(
    id=_OPT_IN_PROVENANCE,
    label="Opt-in dataset",
    description="A test table.",
    opt_in=True,
    absent_observation="unknown",
    account="provider",
    rank=10,
)


def _export_two_system_graph(coverage: CoverageJoin, **overrides) -> dict:
    graph = _two_system_graph()
    return export_index(
        graph,
        party_reader=graph,
        graph_endpoint="https://fake.example",
        coverage=coverage,
        code_systems=overrides.pop("code_systems", (_HIERARCHICAL, _FLAT)),
        measure_axes=(),
        datasets=overrides.pop("datasets", _TEST_DATASETS),
        partly_stated_values=overrides.pop("partly_stated_values", ()),
        broad_readings=overrides.pop("broad_readings", BROAD_READINGS),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )


def test_export_index_joins_each_rows_sorted_provenances_and_stamps_no_build():
    coverage = CoverageJoin(
        provenances={
            "SV_Disbursement_Gross": (_TEST_PROVENANCE,),
            "SV_Disbursement_NoNetting": (_TEST_PROVENANCE,),
            "SV_Commitment_Obligation": (_TEST_PROVENANCE,),
            "SV_Not_In_The_Graph": (_TEST_PROVENANCE,),
        },
        parties={},
    )

    document = _export_two_system_graph(coverage)

    provenances = {row["dcid"]: row["datasets"] for row in document["statvars"]}
    assert provenances == {
        "SV_Disbursement_Gross": [_TEST_PROVENANCE],
        "SV_Disbursement_NoNetting": [_TEST_PROVENANCE],
        "SV_Commitment_Obligation": [_TEST_PROVENANCE],
        "SV_Commitment_NoFlow": [],
    }
    assert document["stamp"]["coverage_build"] is None
    assert document["stamp"]["exported_at"] == ""
    assert document["stamp"]["statvars_without_coverage"] == 1


@pytest.mark.parametrize(
    "written",
    [
        {},
        {"ratio_base_axis": "destination"},
        {"members_report_overlapping_accounts": True},
    ],
)
def test_export_index_writes_dataset_declarations_and_they_round_trip(
    tmp_path: Path, written: dict
):
    declared = dataclasses.replace(_OPT_IN, **written)
    graph = _two_system_graph()
    document = export_index(
        graph,
        party_reader=graph,
        graph_endpoint="https://fake.example",
        coverage=_covered(graph, _OPT_IN_PROVENANCE),
        code_systems=(
            _HIERARCHICAL,
            dataclasses.replace(
                _FLAT, summable=False, declared_by_every_statvar_of=(_OPT_IN_PROVENANCE,)
            ),
        ),
        measure_axes=(),
        datasets=(declared,),
        partly_stated_values=(),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
    )

    assert document["datasets"] == [
        {
            "id": _OPT_IN_PROVENANCE,
            "label": "Opt-in dataset",
            "description": "A test table.",
            "opt_in": True,
            "absent_observation": "unknown",
            "account": "provider",
            "rank": 10,
            "invariants": {},
            **written,
            "members": [_OPT_IN_PROVENANCE],
        }
    ]
    out = tmp_path / "with_datasets.json"
    out.write_text(json.dumps(document))
    index = load_index(out)
    assert index.datasets[_OPT_IN_PROVENANCE] == declared
    assert {row.datasets for row in index.statvars} == {(_OPT_IN_PROVENANCE,)}


@pytest.mark.parametrize(
    ("overlapping", "refused"),
    [
        pytest.param((_OPT_IN_PROVENANCE,), False, id="one-declaring-dataset"),
        pytest.param((_OPT_IN_PROVENANCE, _TEST_PROVENANCE), True, id="two-declaring-datasets"),
    ],
)
def test_an_export_holds_at_most_one_dataset_whose_members_report_overlapping_accounts(
    overlapping: tuple[str, ...], refused: bool
):
    datasets = tuple(
        dataclasses.replace(dataset, members_report_overlapping_accounts=dataset.id in overlapping)
        for dataset in (*_TEST_DATASETS, _OPT_IN)
    )
    coverage = _covered(_two_system_graph())
    code_systems = (
        _HIERARCHICAL,
        dataclasses.replace(_FLAT, declared_by_every_statvar_of=(_OPT_IN_PROVENANCE,)),
    )

    if refused:
        with pytest.raises(ExportRefused, match=r"TestDataset.*OptInDataset"):
            _export_two_system_graph(coverage, datasets=datasets, code_systems=code_systems)
    else:
        document = _export_two_system_graph(coverage, datasets=datasets, code_systems=code_systems)
        assert {
            row["id"]
            for row in document["datasets"]
            if row.get("members_report_overlapping_accounts")
        } == set(overlapping)


_NATIONAL_PIN = {"national_currency": {"role": "observationAbout"}}


@pytest.mark.parametrize(
    ("south_unit", "members", "refused"),
    [
        pytest.param("CurrencyUSD", {"Ledger": ("p/North", "p/South")}, False, id="same-unit"),
        pytest.param("CurrencyEUR", {}, False, id="two-plain-tables"),
        pytest.param(_NATIONAL_PIN, {"Ledger": ("p/North", "p/South")}, True, id="two-units"),
        pytest.param(None, {"Ledger": ("p/North", "p/South")}, True, id="one-member-pins"),
    ],
)
def test_an_export_pins_a_code_of_one_dataset_to_one_unit(
    south_unit: str | dict | None, members: dict[str, tuple[str, ...]], refused: bool
):
    rows = [
        {"provenance": "p/North", "code": "LEDGER.CD", "dcids": ["sv/n"], "unit": "CurrencyUSD"},
        {"provenance": "p/South", "code": "LEDGER.CD", "dcids": ["sv/s"]}
        | ({"unit": south_unit} if south_unit is not None else {}),
    ]

    if not refused:
        verify_one_unit_per_dataset_code(rows, members)
        return
    south_held = (
        "(unpinned)"
        if south_unit is None
        else json.dumps(south_unit, sort_keys=True)
        if isinstance(south_unit, dict)
        else south_unit
    )
    with pytest.raises(ExportRefused, match="Ledger") as refusal:
        verify_one_unit_per_dataset_code(rows, members)
    assert (refusal.value.code, refusal.value.rows) == (
        SOURCE_CODE_UNIT_CONFLICT,
        (("Ledger", "LEDGER.CD", *sorted(["CurrencyUSD", south_held])),),
    )


def test_export_index_writes_the_declared_slot_defaults_and_broad_readings_and_they_round_trip():
    document = _export_two_system_graph(_covered(_two_system_graph()))

    assert parse_index(document).broad_readings == BROAD_READINGS

    assert parse_index(document).shape_slot_defaults == (
        ShapeSlotDefault(
            population_type="BirthEvent", property_dcid="medicalStatus", value_dcid="LiveBirth"
        ),
        ShapeSlotDefault(
            population_type="FinancialPosition",
            property_dcid="financialPositionType",
            value_dcid="AmountOutstanding",
        ),
    )


@pytest.mark.parametrize(
    ("value", "unless_bound", "held_with", "refused"),
    [
        ("Commitment", "sysFlat", "SysFlatB", False),
        ("Disbursement", "nettingBasis", "Gross", True),
        ("Disbursement", "sysFlat", "SysFlatB", True),
    ],
    ids=["every-row-holds-it", "a-row-states-nothing", "a-row-holds-another-value"],
)
def test_a_broad_reading_is_refused_where_a_row_of_its_value_lacks_the_value_it_holds_with(
    value: str, unless_bound: str, held_with: str, refused: bool
):
    """Naming a value on `unless_bound` names the narrow value only where every row holding
    it holds `held_with`. A disbursement row states no netting basis, and both state flat
    alpha, so a reading of the disbursement flow type unless either is named is refused."""
    reading = BroadReading(
        property_dcid="financialFlowType" if value == "Disbursement" else "financialObligationType",
        value_dcid=value,
        reads_as="Total",
        unless_bound=unless_bound,
        held_with=held_with,
        note="Read broadly.",
    )
    coverage = _covered(_two_system_graph())

    if refused:
        with pytest.raises(ExportRefused, match=f"without {unless_bound}={held_with}"):
            _export_two_system_graph(coverage, broad_readings=(reading,))
    else:
        document = _export_two_system_graph(coverage, broad_readings=(reading,))
        assert parse_index(document).broad_readings == (reading,)


def test_the_aid_tables_declare_whose_base_a_ratio_divides_by():
    """DAC1 states ODA as a share of the donor's GNI and DAC2a as a share of the recipient's."""
    crs, imputed, dac1, dac2a, dac2b, *climate = (dataset.id for dataset in DATASETS)

    assert {dataset.id: dataset.ratio_base_axis for dataset in DATASETS} == {
        crs: None,
        imputed: None,
        dac1: "origin",
        dac2a: "destination",
        dac2b: None,
    } | dict.fromkeys(climate)


def test_an_export_with_a_row_without_its_datasets_declared_invariant_does_not_load():
    graph = _two_system_graph()
    declared = dataclasses.replace(_TEST_DATASETS[0], invariants={"sysHier": "SysHierRoot"})
    document = _export_two_system_graph(_covered(graph), datasets=(declared,))

    with pytest.raises(IndexFormatError, match=r"sysHier=.*declares sysHier='SysHierRoot'"):
        parse_index(document)


def test_content_hash_moves_with_a_dataset_declaration_and_with_a_rows_provenances():
    graph = _two_system_graph()
    base = _export_two_system_graph(_covered(graph))
    relabelled = _export_two_system_graph(
        _covered(graph), datasets=(dataclasses.replace(_TEST_DATASETS[0], label="Renamed"),)
    )
    uncovered_row = _export_two_system_graph(
        CoverageJoin(
            provenances={
                dcid: (_TEST_PROVENANCE,)
                for dcid in graph.forward_arcs
                if dcid != "SV_Commitment_NoFlow"
            },
            parties={},
        )
    )

    assert relabelled["stamp"]["content_hash"] != base["stamp"]["content_hash"]
    assert uncovered_row["stamp"]["content_hash"] != base["stamp"]["content_hash"]


def test_export_graph_blocks_holds_the_documents_blocks_without_datasets_members_parties_or_stamp():
    graph = _two_system_graph()
    blocks = export_graph_blocks(
        graph,
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=(),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        whole_total_sets=(),
    )
    document = _export_two_system_graph(_covered(graph))

    assert set(blocks) == set(document) - {"stamp", "parties"}
    assert all("datasets" not in row for row in blocks["statvars"])
    assert all("members" not in row for row in blocks["datasets"])
    for block, rows in blocks.items():
        if block not in {"statvars", "datasets"}:
            assert rows == document[block], block
    assert blocks["statvars"] == [
        {key: value for key, value in row.items() if key != "datasets"}
        for row in document["statvars"]
    ]
    assert blocks["datasets"] == [
        {key: value for key, value in row.items() if key != "members"}
        for row in document["datasets"]
    ]
    with pytest.raises(IndexFormatError):
        parse_index({"stamp": document["stamp"], **blocks})

    counts = stamp_counts(blocks)
    assert counts["code_counts"] == document["stamp"]["code_counts"]
    assert counts["statvar_shape_counts"] == document["stamp"]["statvar_shape_counts"]
    assert content_hash(blocks) != document["stamp"]["content_hash"]
    hashed = {key: document[key] for key in (*blocks, "parties")}
    assert content_hash(hashed) == document["stamp"]["content_hash"]


_NEVER_STATED = (
    PartlyStatedValue(
        provenance=_TEST_PROVENANCE, property_dcid="financialFlowType", value_dcid="Nowhere"
    ),
)


def test_export_graph_blocks_emits_the_partly_stated_values_it_is_given():
    blocks = export_graph_blocks(
        _two_system_graph(),
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=(),
        datasets=_TEST_DATASETS,
        partly_stated_values=_NEVER_STATED,
    )

    assert blocks["partly_stated_values"] == [_partly_stated_value_to_dict(_NEVER_STATED[0])]


def test_an_export_declaring_a_partly_stated_value_no_row_bears_out_does_not_load():
    """A declaration the rows contradict leaves a document `parse_index` refuses."""
    document = _export_two_system_graph(
        _covered(_two_system_graph()), partly_stated_values=_NEVER_STATED
    )

    with pytest.raises(IndexFormatError):
        parse_index(document)


_AT_BIRTH = ImpliedValue(
    population_type="Person",
    measured_property="lifeExpectancy",
    property_dcid="age",
    value_dcid="Years0",
)


@pytest.mark.parametrize(
    ("arcs", "refused"),
    [
        pytest.param(
            {"populationType": ("Person",), "measuredProperty": ("lifeExpectancy",)},
            False,
            id="a-statvar-of-the-measure-states-the-value",
        ),
        pytest.param(
            {"populationType": ("Person",), "measuredProperty": ("count",)},
            True,
            id="only-another-measure-states-it",
        ),
    ],
)
def test_an_implied_value_no_statvar_of_its_measure_states_is_unstated(arcs, refused):
    """The index holds no row of a catalogue family, so the live check reads the graph: some
    StatVar of the measure must state the value on the property."""
    graph = _FakeGraph(forward_arcs={"LifeExpectancy_Person_0Years": {**arcs, "age": ("Years0",)}})

    assert unstated_implied_values(graph, [_AT_BIRTH]) == ([_AT_BIRTH] if refused else [])
    assert graph.calls == [
        ("Years0", "age", (("measuredProperty", "lifeExpectancy"), ("populationType", "Person")))
    ]


def test_an_export_with_a_declared_dataset_with_no_row_does_not_load():
    document = _export_two_system_graph(CoverageJoin(provenances={}, parties={}))

    with pytest.raises(IndexFormatError, match=r"provenance/TestDataset.*no StatVar row"):
        parse_index(document)


_LISTED_PROVENANCE = "provenance/ListedDataset"


def _code_arcs(*values: tuple[str, str]) -> dict:
    """A full forward read holding the `sourceIndicatorCode` values `values`, each a
    `(provenance, code)` pair, as the graph sends it."""
    return {
        "sourceIndicatorCode": {
            "nodes": [{"provenanceId": provenance, "value": code} for provenance, code in values]
        }
    }


def _graph_with_listed(*extra: str) -> _FakeGraph:
    """The two-system graph plus StatVars on a CRS-like row's five-tuple that declare no code
    system, as IDS series do: `SV_Listed_Disbursement` and each of `extra`, each carrying the
    series code `LST.DISB` under the listed dataset."""
    graph = _two_system_graph()
    for dcid in ("SV_Listed_Disbursement", *extra):
        graph.wire_arcs[dcid] = _code_arcs((_LISTED_PROVENANCE, "LST.DISB"))
        graph.forward_arcs[dcid] = {
            "typeOf": ("StatisticalVariable",),
            "constraintProperties": ("financialFlowType",),
            "populationType": ("FinancialFlow",),
            "measuredProperty": ("amount",),
            "statType": ("measuredValue",),
            "measurementQualifier": ("Nominal",),
            "observationProperties": ("financingRecipient",),
            "financialFlowType": ("Disbursement",),
        }
    return graph


def _export_with_listed(graph: _FakeGraph, provenances: dict[str, tuple[str, ...]]) -> dict:
    return export_index(
        graph,
        party_reader=graph,
        graph_endpoint="https://fake.example",
        coverage=CoverageJoin(
            provenances={**_covered(_two_system_graph()).provenances, **provenances},
            parties={},
        ),
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=(),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        total_groups={},
        whole_totals={},
        whole_total_sets=(),
        party_kind_overrides={},
        listed_datasets=(_LISTED_PROVENANCE,),
    )


def test_export_index_lists_the_statvars_of_a_dataset_no_code_system_enumerates(monkeypatch):
    """No code read reaches a StatVar that declares no code system, so the coverage build
    lists it, as a listed row apart from the index rows. Its series codes pass the one-unit
    check (`verify_one_unit_per_dataset_code`)."""
    checked: list[list[dict]] = []
    monkeypatch.setattr(
        "code_index.export.verify_one_unit_per_dataset_code",
        lambda source_codes, _members: checked.append(source_codes),
    )
    document = _export_with_listed(
        _graph_with_listed(), {"SV_Listed_Disbursement": (_LISTED_PROVENANCE,)}
    )

    assert checked == [document["source_codes"]]

    index = parse_index(document)
    assert [row.dcid for row in index.listed_statvars] == ["SV_Listed_Disbursement"]
    assert index.listed_statvars[0].datasets == (_LISTED_PROVENANCE,)
    assert index.listed_statvars[0].constraint_properties == {"financialFlowType": "Disbursement"}
    assert "SV_Listed_Disbursement" not in {row.dcid for row in index.statvars}


def test_export_index_refuses_a_statvar_of_a_listed_five_tuple_it_neither_exports_nor_lists():
    """Members elected from the index stand for every StatVar of a listed row's five-tuple,
    so a StatVar there the coverage build does not list refuses the export, named."""
    with pytest.raises(ExportRefused, match=r"1 StatVar.*SV_Unlisted_Disbursement"):
        _export_with_listed(
            _graph_with_listed("SV_Unlisted_Disbursement"),
            {"SV_Listed_Disbursement": (_LISTED_PROVENANCE,)},
        )


def test_export_index_refuses_a_listed_dataset_the_build_holds_no_statvar_of():
    with pytest.raises(ExportRefused, match=r"provenance/ListedDataset.*no StatVar"):
        _export_with_listed(_graph_with_listed(), {})


def test_export_index_writes_each_listed_statvar_s_series_codes_upper_cased():
    graph = _graph_with_listed()
    graph.wire_arcs["SV_Listed_Disbursement"] = _code_arcs(
        (_LISTED_PROVENANCE, "lst.disb"), (_LISTED_PROVENANCE, " LST.OTHER ")
    )
    document = _export_with_listed(graph, {"SV_Listed_Disbursement": (_LISTED_PROVENANCE,)})

    assert document["source_codes"] == [
        {"provenance": _LISTED_PROVENANCE, "code": "LST.DISB", "dcids": ["SV_Listed_Disbursement"]},
        {
            "provenance": _LISTED_PROVENANCE,
            "code": "LST.OTHER",
            "dcids": ["SV_Listed_Disbursement"],
        },
    ]
    assert parse_index(document).source_code_members("lst.disb") == {
        _LISTED_PROVENANCE: ("SV_Listed_Disbursement",)
    }


def test_export_index_refuses_a_listed_statvar_with_no_series_code():
    graph = _graph_with_listed()
    graph.wire_arcs["SV_Listed_Disbursement"] = {}
    with pytest.raises(ExportRefused, match=r"1 listed StatVar.*SV_Listed_Disbursement"):
        _export_with_listed(graph, {"SV_Listed_Disbursement": (_LISTED_PROVENANCE,)})


def test_an_export_with_a_code_whose_arc_provenance_the_coverage_does_not_give_does_not_load():
    graph = _graph_with_listed()
    graph.wire_arcs["SV_Listed_Disbursement"] = _code_arcs(("provenance/Elsewhere", "LST.DISB"))
    document = _export_with_listed(graph, {"SV_Listed_Disbursement": (_LISTED_PROVENANCE,)})

    with pytest.raises(IndexFormatError, match="provenance/Elsewhere"):
        parse_index(document)


def test_export_source_codes_keys_a_recorded_ids_read_on_its_arc_provenance():
    """`source_code_arcs.json` holds the `sourceIndicatorCode` arc of the two dev-graph IDS
    StatVars of `DT.TDS.DEGG.CD`, cut from their full forward reads."""
    recorded = json.loads(
        (Path(__file__).parent / "fixtures" / "source_code_arcs.json").read_text()
    )
    graph = _FakeGraph(forward_arcs={}, wire_arcs=recorded)

    assert export_source_codes(graph, sorted(recorded)) == [
        {
            "provenance": "provenance/WorldBankInternationalDebtStatistics",
            "code": "DT.TDS.DEGG.CD",
            "dcids": sorted(recorded),
        }
    ]


_WEO = "provenance/IMFWorldEconomicOutlook"
_NATIONAL = NationalCurrency(role="observationAbout")


def _weo_graph() -> _FakeGraph:
    """A WEO GDP StatVar with two codes and an IDS pair with two unpinned codes."""
    ids = "provenance/WorldBankInternationalDebtStatistics"
    return _FakeGraph(
        forward_arcs={},
        wire_arcs={
            "Weo_Gdp": _code_arcs((_WEO, "NGDP"), (_WEO, "NGDPD")),
            "Weo_GdpPc": _code_arcs((_WEO, "NGDPPC")),
            "Ids_Net": _code_arcs((ids, "DT.NFL.IMFC.CD"), (ids, "DT.NFL.MIDA.CD")),
        },
    )


_WEO_UNITS = {"Weo_Gdp": {_WEO: {"CurrencyUSD", "CurrencyKES"}}, "Weo_GdpPc": {_WEO: {"Percent"}}}
_WEO_PINS = {(_WEO, "NGDP"): _NATIONAL, (_WEO, "NGDPD"): "CurrencyUSD"}
# Shaped like the dev release: Kenya publishes in its own currency, Liberia publishes US
# dollars against its Liberian dollar.
_WEO_PLACE_UNITS = {
    "Weo_Gdp": {
        _WEO: {
            ("country/KEN", "CurrencyKES"),
            ("country/KEN", "CurrencyUSD"),
            ("country/LBR", "CurrencyUSD"),
        }
    }
}
_NATIONAL_CURRENCIES = {"country/KEN": ["KES"], "country/LBR": ["LRD"]}
# The observation properties each StatVar declares: WEO's GDP is subject-only.
_WEO_ROLES = {"Weo_Gdp": (), "Weo_GdpPc": (), "Ids_Net": ("creditor", "debtor")}


def test_export_source_codes_writes_each_pin_and_passes_an_unpinned_pair():
    rows = export_source_codes(
        _weo_graph(),
        ["Weo_Gdp", "Ids_Net"],
        pins=_WEO_PINS,
        units=_WEO_UNITS,
        roles=_WEO_ROLES,
        place_units=_WEO_PLACE_UNITS,
        national_currencies=_NATIONAL_CURRENCIES,
    )

    assert {row["code"]: row.get("unit") for row in rows} == {
        "NGDP": {"national_currency": {"role": "observationAbout"}},
        "NGDPD": "CurrencyUSD",
        "DT.NFL.IMFC.CD": None,
        "DT.NFL.MIDA.CD": None,
    }
    assert not any("unit" in row for row in rows if row["provenance"] != _WEO)


@pytest.mark.parametrize(
    ("pins", "units", "roles", "code"),
    [
        (
            {**_WEO_PINS, (_WEO, "NOT_HELD"): "CurrencyUSD"},
            _WEO_UNITS,
            _WEO_ROLES,
            "source_code_unit_drift",
        ),
        (
            {**_WEO_PINS, (_WEO, "NGDPD"): "CurrencyEUR"},
            _WEO_UNITS,
            _WEO_ROLES,
            "source_code_unit_drift",
        ),
        (
            {(_WEO, "NGDPD"): "CurrencyUSD"},
            _WEO_UNITS,
            _WEO_ROLES,
            "source_code_unit_pins_incomplete",
        ),
        (
            {(_WEO, "NGDP"): "CurrencyUSD", (_WEO, "NGDPD"): "CurrencyUSD"},
            _WEO_UNITS,
            _WEO_ROLES,
            "source_code_unit_pins_incomplete",
        ),
        (
            _WEO_PINS,
            {"Weo_Gdp": {_WEO: {"CurrencyUSD", "ConstantPriceUSDollar2015", "Percent"}}},
            _WEO_ROLES,
            "source_code_unit_drift",
        ),
        (
            _WEO_PINS,
            {"Weo_Gdp": {_WEO: {"CurrencyUSD"}, "provenance/Other": {"CurrencyKES"}}},
            _WEO_ROLES,
            "source_code_unit_drift",
        ),
        (
            _WEO_PINS,
            _WEO_UNITS,
            {**_WEO_ROLES, "Weo_Gdp": ("observationAbout", "donorSector")},
            "source_code_unit_drift",
        ),
        (_WEO_PINS, _WEO_UNITS, {}, "source_code_unit_drift"),
    ],
    ids=[
        "code-not-held",
        "unit-without-facet",
        "sibling-unpinned",
        "pins-equal",
        "national-without-another-currency",
        "national-currency-under-another-provenance",
        "national-on-a-role-bearing-statvar",
        "national-with-roles-unread",
    ],
)
def test_export_source_codes_refuses_a_pin_the_graph_contradicts(pins, units, roles, code):
    with pytest.raises(ExportRefused) as refused:
        export_source_codes(_weo_graph(), ["Weo_Gdp"], pins=pins, units=units, roles=roles)

    assert refused.value.code == code


@pytest.mark.parametrize(
    ("place_units", "national_currencies"),
    [
        (
            {"Weo_Gdp": {_WEO: {("country/KEN", "CurrencyUSD"), ("country/KEN", "CurrencyEUR")}}},
            _NATIONAL_CURRENCIES,
        ),
        (
            {"Weo_Gdp": {_WEO: {("country/LBR", "CurrencyUSD"), ("country/KEN", "CurrencyUSD")}}},
            {"country/KEN": ["KES"], "country/LBR": ["LRD"]},
        ),
        (_WEO_PLACE_UNITS, {}),
        (
            {"Weo_Gdp": {"provenance/Other": {("country/KEN", "CurrencyKES")}}},
            _NATIONAL_CURRENCIES,
        ),
        # A place naming several currencies has no own currency, as Search and a mint read it.
        (
            {"Weo_Gdp": {_WEO: {("country/ZWE", "CurrencyUSD")}}},
            {"country/ZWE": ["USD", "ZWL"]},
        ),
    ],
    ids=[
        "kenya-only-usd-and-eur",
        "places-publish-usd-against-their-own-currency",
        "no-national-currency-read",
        "matching-facet-under-another-provenance",
        "matching-place-names-several-currencies",
    ],
)
def test_export_source_codes_refuses_a_national_pin_no_place_publishes_in_its_currency(
    place_units, national_currencies
):
    units = {"Weo_Gdp": {_WEO: {"CurrencyUSD", "CurrencyEUR"}}}
    with pytest.raises(ExportRefused) as refused:
        export_source_codes(
            _weo_graph(),
            ["Weo_Gdp"],
            pins=_WEO_PINS,
            units=units,
            roles=_WEO_ROLES,
            place_units=place_units,
            national_currencies=national_currencies,
        )

    assert refused.value.code == "source_code_unit_drift"
    assert refused.value.rows == ((_WEO, "NGDP"),)


def test_export_index_writes_the_parent_of_each_listed_constraint_value_that_has_one():
    graph = _graph_with_listed()
    graph.forward_arcs["Disbursement"] = {
        **graph.forward_arcs["Disbursement"],
        "specializationOf": ("FinancialFlowAny",),
    }
    document = _export_with_listed(graph, {"SV_Listed_Disbursement": (_LISTED_PROVENANCE,)})

    assert document["value_parents"] == [{"dcid": "Disbursement", "parent": "FinancialFlowAny"}]
    assert parse_index(document).value_ancestors("Disbursement") == ("FinancialFlowAny",)


def test_export_value_parents_writes_each_chain_and_refuses_two_parents_or_a_cycle():
    statvars = [{"constraint_properties": {"idsDebtorType": "Child", "guaranteeStatus": "Flat"}}]
    graph = _FakeGraph(
        forward_arcs={
            "Child": {"specializationOf": ("Parent",)},
            "Parent": {"specializationOf": ("Root",)},
            "Root": {},
            "Flat": {},
        }
    )
    assert export_value_parents(graph, statvars) == [
        {"dcid": "Child", "parent": "Parent"},
        {"dcid": "Parent", "parent": "Root"},
    ]

    graph.forward_arcs["Root"] = {"specializationOf": ("Child",)}
    with pytest.raises(ExportRefused, match="chain of Child returns to Child"):
        export_value_parents(graph, statvars)

    graph.forward_arcs["Child"] = {"specializationOf": ("Parent", "Other")}
    with pytest.raises(ExportRefused, match="Child's 'specializationOf'"):
        export_value_parents(graph, statvars)


def test_an_export_with_a_provenance_no_dataset_declares_does_not_load():
    graph = _two_system_graph()
    coverage = CoverageJoin(
        provenances=dict.fromkeys(graph.forward_arcs, ("provenance/ThirdSource", _TEST_PROVENANCE)),
        parties={},
    )

    document = _export_two_system_graph(coverage)

    with pytest.raises(IndexFormatError, match=r"provenance/ThirdSource.*no dataset declares"):
        parse_index(document)


def test_export_index_refuses_a_row_lacking_a_system_its_dataset_always_declares():
    graph = _two_system_graph()
    del graph.forward_arcs["SV_Commitment_NoFlow"]["sysFlat"]
    graph.forward_arcs["SV_Commitment_NoFlow"]["constraintProperties"] = (
        "sysHier",
        "financialObligationType",
    )

    with pytest.raises(ExportRefused, match=r"SV_Commitment_NoFlow.*does not declare 'sysFlat'"):
        export_index(
            graph,
            party_reader=graph,
            graph_endpoint="https://fake.example",
            coverage=_covered(graph),
            code_systems=(_HIERARCHICAL, _FLAT),
            measure_axes=(),
            datasets=_TEST_DATASETS,
            partly_stated_values=(),
            total_groups={},
            whole_totals={},
            whole_total_sets=(),
            party_kind_overrides={},
        )


def _aid_type_config(*, declared_by_every_statvar_of: tuple[str, ...]) -> CodeSystemConfig:
    return CodeSystemConfig(
        code_system="sysAidType",
        enum_dcid="SysAidTypeEnum",
        expected_hierarchical=False,
        disjoint_from_children=True,
        summable=False,
        absent_reading="not_declared",
        declared_by_every_statvar_of=declared_by_every_statvar_of,
        plain_name="aid type",
    )


def test_each_dataset_is_enumerated_through_its_own_largest_complete_system():
    # P1's read truncates. The first dataset splits it on sysFinance, which the second
    # dataset's rows do not declare, and the second dataset splits it on sysAidType.
    plain = {f"SV_Plain_{i}": _statvar(finance="F1" if i % 2 else "F2") for i in range(4)}
    opt_in = {f"SV_OptIn_{i}": {"sysPurpose": ("P1",), "sysAidType": ("A1",)} for i in range(2)}
    graph = _FakeGraph(forward_arcs=plain | opt_in, page_size=3)
    purpose = dataclasses.replace(
        _purpose_config(), declared_by_every_statvar_of=(_TEST_PROVENANCE, _OPT_IN_PROVENANCE)
    )
    finance = _finance_config()
    aid_type = _aid_type_config(declared_by_every_statvar_of=(_OPT_IN_PROVENANCE,))
    code_rows_by_system = {
        "sysPurpose": [{"dcid": "P1"}, {"dcid": "P2"}, {"dcid": "P3"}],
        "sysFinance": [{"dcid": "F1"}, {"dcid": "F2"}],
        "sysAidType": [{"dcid": "A1"}],
    }

    dcids, _ = enumerate_statvar_dcids(
        graph, code_rows_by_system, (purpose, finance, aid_type), (*_TEST_DATASETS, _OPT_IN)
    )

    assert set(dcids) == set(plain) | set(opt_in)
    assert any(
        base == "sysPurpose" and "sysAidType" in dict(filters or ())
        for _, base, filters in graph.calls
    )

    # Enumerating the first dataset alone drops them, and the coverage check says so.
    with pytest.raises(ExportRefused, match=r"sysAidType='A1' carries .*SV_OptIn_0"):
        enumerate_statvar_dcids(
            graph, code_rows_by_system, (purpose, finance, aid_type), _TEST_DATASETS
        )


def test_a_dataset_no_code_system_lists_refuses_enumeration():
    graph = _FakeGraph(forward_arcs={"SV_A": _statvar()})

    with pytest.raises(ExportRefused, match="cannot choose an enumeration spine"):
        enumerate_statvar_dcids(
            graph,
            {"sysPurpose": [{"dcid": "P1"}], "sysAidType": [{"dcid": "A1"}]},
            (_purpose_config(), _aid_type_config(declared_by_every_statvar_of=())),
            (_OPT_IN,),
        )


def test_the_fixture_configuration_lists_each_system_under_the_datasets_that_always_declare_it():
    crs, imputed, dac1, dac2a, dac2b, one_climate, crdf, btr, iati = (
        dataset.id for dataset in DATASETS
    )
    assert [dataset.opt_in for dataset in DATASETS] == [
        False,
        True,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
    ]

    assert {
        config.code_system: set(config.declared_by_every_statvar_of) for config in CODE_SYSTEMS
    } == {
        "crsPurpose": {crs, imputed, iati},
        "crsTypeOfFinance": {crs, iati},
        "crsCooperationModality": {iati},
        "crsTypeOfFlow": {crs, imputed, iati},
        "dac2aAidType": {imputed, dac2a},
        "dac1AidType": {dac1},
        "dac2bAidType": {dac2b},
        "climatePolicyObjective": {one_climate, crdf, btr},
        "iatiTransactionType": {iati},
    }
    assert [config.code_system for config in CODE_SYSTEMS if not config.classification_codes] == [
        "climatePolicyObjective"
    ]
    assert {config.code_system: config.uncoded for config in CODE_SYSTEMS if config.uncoded} == {
        "crsPurpose": {"CRSPurposeCodeNotReported"},
        "crsTypeOfFinance": {"CRSTypeOfFinanceNotReported"},
        "crsCooperationModality": {"CRSCooperationModalityNotReported"},
        "crsTypeOfFlow": {"CRSTypeOfFlowNotReported"},
        "iatiTransactionType": {"IATITransactionTypeDisbursements"},
    }


# --- A StatVar the index would decide must be an exported row ---

_ORPHAN_SHAPE = {
    "typeOf": ("StatisticalVariable",),
    "populationType": ("FinancialFlow",),
    "measuredProperty": ("amount",),
    "statType": ("measuredValue",),
    "measurementQualifier": ("Nominal",),
    "financialFlowType": ("Disbursement",),
}


def _graph_with_unexported(arcs: dict[str, tuple[str, ...]], **knobs) -> _FakeGraph:
    """Add `SV_Unexported` on the disbursement five-tuple, which the `sysHier` spine misses.

    Its `sysHier` value is no enum code, and the `SysFlatA` spine-coverage read truncates, so the
    enumeration neither reaches nor flags it.
    """
    graph = _two_system_graph()
    graph.forward_arcs["SV_Unexported"] = {**_ORPHAN_SHAPE, **arcs}
    return dataclasses.replace(
        graph, truncate=frozenset({("SysFlatA", "sysFlat"), *knobs.pop("truncate", ())}), **knobs
    )


def _export_blocks(graph: _FakeGraph) -> dict:
    return export_graph_blocks(
        graph, code_systems=(_HIERARCHICAL, _FLAT), measure_axes=(), datasets=_TEST_DATASETS
    )


def test_export_refuses_a_statvar_the_index_would_decide_naming_it():
    """Issue #1090: a StatVar outside the spine enumeration whose constraint properties cover
    an exported row of its five-tuple refuses the export."""
    graph = _graph_with_unexported(
        {
            "constraintProperties": ("sysHier", "sysFlat", "financialFlowType"),
            "sysHier": ("SysHierStray",),
            "sysFlat": ("SysFlatA",),
        }
    )

    with pytest.raises(ExportRefused, match=r"1 StatVar\(s\).*\['SV_Unexported'\]"):
        _export_blocks(graph)


@pytest.mark.parametrize(
    "arcs",
    [
        pytest.param(
            {"constraintProperties": ("sysFlat", "financialFlowType"), "sysFlat": ("SysFlatA",)},
            id="keys-cover-no-exported-row",
        ),
        pytest.param(
            {
                "constraintProperties": ("sysHier", "sysFlat", "financialFlowType"),
                "sysHier": ("SysHierStray",),
                "sysFlat": ("SysFlatA",),
                "measurementDenominator": ("Count_Person",),
            },
            id="other-denominator",
        ),
    ],
)
def test_export_passes_an_unexported_statvar_the_index_would_not_decide(arcs):
    graph = _graph_with_unexported(arcs)

    blocks = _export_blocks(graph)

    assert "SV_Unexported" not in {row["dcid"] for row in blocks["statvars"]}
    assert ("amount", "measuredProperty") in {(dcid, prop) for dcid, prop, _ in graph.calls}


@pytest.mark.parametrize(
    ("key_sets", "expected"),
    [
        pytest.param(
            {frozenset({"sysHier", "sysFlat"}), frozenset({"sysHier", "sysFlat", "sysOther"})},
            [frozenset({"sysHier", "sysFlat"})],
            id="optional-system-folds-into-the-smaller-set",
        ),
        pytest.param(
            {frozenset({"sysHier", "financialFlowType"}), frozenset({"sysFlat", "nettingBasis"})},
            [frozenset({"sysFlat"}), frozenset({"sysHier"})],
            id="two-datasets-with-disjoint-systems-read-apart",
        ),
        pytest.param(
            {frozenset({"financialFlowType"}), frozenset({"sysFlat"})},
            [frozenset()],
            id="a-row-with-no-system-reads-unsplit",
        ),
    ],
)
def test_five_tuple_reads_split_on_each_minimal_system_set(key_sets, expected):
    code_rows_by_system = {system: [] for system in ("sysHier", "sysFlat", "sysOther")}

    assert _minimal_system_sets(key_sets, code_rows_by_system) == expected


def test_export_refuses_a_five_tuple_subject_the_graph_holds_no_node_for():
    graph = _graph_with_unexported(
        {"constraintProperties": ("sysFlat", "financialFlowType"), "sysFlat": ("SysFlatA",)},
        unreadable=frozenset({"SV_Unexported"}),
    )

    with pytest.raises(ExportRefused, match=r"SV_Unexported is a <-measuredProperty subject"):
        _export_blocks(graph)


def test_export_refuses_a_five_tuple_read_still_truncated_after_every_code_axis():
    graph = _graph_with_unexported({}, truncate={("amount", "measuredProperty")})

    with pytest.raises(ExportRefused, match=r"exhausted every partition property.*'amount'"):
        _export_blocks(graph)


_FIXTURE_CODES = [
    {"dcid": row.dcid, "code_system": row.code_system, "parent": row.parent}
    for row in load_index(INDEX_FIXTURE).codes
]


@pytest.mark.parametrize(
    "group",
    [group for group in _synonym_groups(CONCEPTS, _FIXTURE_CODES) if len(group) > 1],
    ids=lambda group: "+".join(d for _s, d in group),
)
def test_every_code_of_a_concept_group_reads_the_same_texts(group):
    """Codes of different tables that name one concept exactly carry one set of texts in the
    fixture index, so a query phrase reads on all of them or none: DAC2a's humanitarian aid
    (216) reads as the CRS's humanitarian aid (700), the parent of its three purposes."""
    index = load_index(INDEX_FIXTURE)
    rows = [index.code_by_dcid(dcid) for _system, dcid in group]
    assert all(row is not None for row in rows)
    texts = [
        {text.strip().casefold() for text in (row.label, *row.synonyms)}
        for row in rows
        if row is not None
    ]

    assert all(member == texts[0] for member in texts)


def _concept(concept_id: str, *members: tuple[str, ...], absent: tuple[str, ...] = ()) -> Concept:
    """A concept of single-system members, each `(code_system, *codes)`."""
    return Concept(
        id=concept_id,
        members=tuple(
            ConceptMember(codes=(MemberCodes(code_system=system, codes=codes),))
            for system, *codes in members
        ),
        absent=absent,
    )


@pytest.mark.parametrize(
    ("concepts", "message"),
    [
        pytest.param(
            [_concept("x", ("sysA", "A1"), ("sysA", "A2"))], "more than once", id="one-system"
        ),
        pytest.param(
            [_concept("x", ("sysA", "A1"), ("sysB", "B1"), absent=("sysB",))],
            "more than once",
            id="member-and-absent",
        ),
        pytest.param(
            [_concept("x", ("sysA", "A1"), ("sysB", "B1")), _concept("y", ("sysA", "A1"))],
            "same codes",
            id="code-in-two-concepts",
        ),
        pytest.param(
            [_concept("x", ("sysA", "A1")), _concept("x", ("sysB", "B1"))],
            "more than once",
            id="repeated-id",
        ),
        pytest.param(
            [_concept("x", ("sysA", "A9"), ("sysB", "B1"))], "no sysA row", id="missing-code"
        ),
    ],
)
def test_a_malformed_concept_refuses(concepts, message):
    rows = [
        {"dcid": dcid, "code_system": system, "label": dcid.lower(), "synonyms": []}
        for system, dcid in (("sysA", "A1"), ("sysA", "A2"), ("sysB", "B1"), ("sysC", "C1"))
    ]

    with pytest.raises(ExportRefused, match=message):
        _apply_concept_groups(rows, concepts, {"sysA", "sysB", "sysC"})


@pytest.mark.parametrize(
    ("siblings", "synonyms"),
    [
        pytest.param(("A1", "A2"), [["b1"], [], [], ["a0"], []], id="every-child"),
        pytest.param(("A1", "A2", "A3"), [[], [], [], [], []], id="some-children"),
    ],
)
def test_a_multi_code_member_reads_as_the_parent_of_every_child_and_inexact_takes_none(
    siblings: tuple[str, ...], synonyms: list[list[str]]
):
    """`exact` members share labels and synonyms: a single-code member as its code, and a
    multi-code member as the parent whose every child it binds. A member binding some
    children of a parent, and a narrower member, take no other code's texts."""
    rows = [
        {"dcid": "A0", "code_system": "sysA", "label": "a0", "synonyms": [], "parent": None},
        *(
            {
                "dcid": dcid,
                "code_system": "sysA",
                "label": dcid.lower(),
                "synonyms": [],
                "parent": "A0",
            }
            for dcid in siblings
        ),
        *(
            {"dcid": dcid, "code_system": system, "label": dcid.lower(), "synonyms": []}
            for system, dcid in (("sysB", "B1"), ("sysC", "C1"))
        ),
    ]
    concept = Concept(
        id="x",
        members=(
            ConceptMember(codes=(MemberCodes(code_system="sysA", codes=("A1", "A2")),)),
            ConceptMember(codes=(MemberCodes(code_system="sysB", codes=("B1",)),)),
            ConceptMember(
                codes=(MemberCodes(code_system="sysC", codes=("C1",)),), relation="narrower"
            ),
        ),
    )

    _apply_concept_groups(rows, [concept], {"sysA", "sysB", "sysC"})

    by_dcid = {row["dcid"]: row["synonyms"] for row in rows}
    assert [by_dcid[dcid] for dcid in ("A0", "A1", "A2", "B1", "C1")] == synonyms


@pytest.mark.parametrize(
    ("quantities", "message"),
    [
        pytest.param(
            [
                dataclasses.replace(
                    QUANTITIES[0], scopes={"provenance/OECDDAC2A": "no_such_concept"}
                )
            ],
            "undeclared concepts",
            id="unknown-scope",
        ),
        pytest.param(
            [dataclasses.replace(QUANTITIES[0], caveats={"provenance/Other": ("x",)})],
            "does not name",
            id="caveat-outside",
        ),
        pytest.param(
            [QUANTITIES[0], dataclasses.replace(QUANTITIES[0], id="again")],
            "repeats datasets",
            id="shared-dataset",
        ),
    ],
)
def test_a_malformed_quantity_refuses(quantities, message):
    with pytest.raises(ExportRefused, match=message):
        _check_quantities(quantities, CONCEPTS)


# --- Party kinds and the groups totals hold ---


def _export_parties(
    types_by_party: dict[str, tuple[str, ...]],
    *,
    parties: frozenset[str] | None = None,
    total_groups: dict[str, TotalGroup] | None = None,
    kind_overrides: dict[str, KindOverride] | None = None,
    names: dict[str, str] | None = None,
    dac_codes: dict[str, tuple[str, ...]] | None = None,
    parents: dict[str, tuple[str, ...]] | None = None,
    private_providers: dict[int, str] | None = None,
    whole_totals: dict[str, WholePopulationTotal] | None = None,
    whole_total_sets: tuple[WholeTotalSet, ...] = (),
    axis: RoleAxis = "destination",
    axes: frozenset[RoleAxis] | None = None,
    published_in: frozenset[str] = frozenset({_TEST_PROVENANCE}),
    published_years: tuple[int, int] = (1960, 2024),
) -> dict:
    """Export the two-system graph with `types_by_party` as graph nodes, named by `names` and
    carrying the `dac_codes` and the `parentEntity` arcs `parents`, and `parties` (all of them by default) as the coverage build's
    parties, published on `axes` (just `axis` by default) by the datasets `published_in` in
    `published_years`."""
    graph = _two_system_graph()
    names = names or {}
    dac_codes = dac_codes or {}
    parents = parents or {}
    graph.forward_arcs.update(
        {
            dcid: {
                "typeOf": types,
                "name": (names[dcid],) if dcid in names else (),
                "dacCode": dac_codes.get(dcid, ()),
                "parentEntity": parents.get(dcid, ()),
            }
            for dcid, types in types_by_party.items()
        }
    )
    published = frozenset(types_by_party) if parties is None else parties
    publication = PartyPublication(
        pairs=frozenset(product(published_in, axes or {axis})),
        years=dict.fromkeys(published_in, published_years),
    )
    coverage = dataclasses.replace(_covered(graph), parties=dict.fromkeys(published, publication))
    return export_index(
        graph,
        party_reader=graph,
        graph_endpoint="https://fake.example",
        coverage=coverage,
        code_systems=(_HIERARCHICAL, _FLAT),
        measure_axes=(),
        datasets=_TEST_DATASETS,
        partly_stated_values=(),
        total_groups=total_groups or {},
        party_kind_overrides=kind_overrides or {},
        private_providers=private_providers or {},
        whole_totals=whole_totals or {},
        whole_total_sets=whole_total_sets,
    )


def test_export_index_writes_each_partys_kind_label_and_the_group_a_total_holds(tmp_path: Path):
    document = _export_parties(
        {
            "country/FRA": ("Country",),
            "country/IND": ("Place", "Country", "Country"),
            "IDA": ("Organization", "ProvisionalNode"),
            "DACAfrica": ("DACGroup",),
            "DACAllRecipients": ("DACGroup",),
            "DACCountriesTotal": ("DACGroup",),
            "DACAfricaUnallocated": ("DACRecipientUnallocatedByCountry",),
        },
        total_groups={
            "DACAfrica": TotalGroup("africa", ("DACAfricaUnallocated",)),
            "DACCountriesTotal": TotalGroup("groups/OECD.DAC", sums_members=False),
        },
        names={
            "country/FRA": "France",
            "DACAfrica": "Africa (DAC)",
            "DACAfricaUnallocated": "Africa, unallocated by country (DAC)",
        },
    )
    out = tmp_path / "index.json"
    out.write_text(json.dumps(document))
    index = load_index(out)

    published, recipient = (_TEST_PROVENANCE,), ("destination",)
    assert index.parties == {
        "country/FRA": PartyRow(
            dcid="country/FRA",
            kind="party",
            party_class="official",
            label="France",
            published=tuple(product(published, recipient)),
            types=("Country",),
        ),
        "country/IND": PartyRow(
            dcid="country/IND",
            kind="party",
            party_class="official",
            published=tuple(product(published, recipient)),
            types=("Country", "Place"),
        ),
        "IDA": PartyRow(
            dcid="IDA",
            kind="party",
            party_class="official",
            published=tuple(product(published, recipient)),
            types=("Organization", "ProvisionalNode"),
        ),
        "DACAfrica": PartyRow(
            dcid="DACAfrica",
            kind="total",
            totals="africa",
            residuals=("DACAfricaUnallocated",),
            label="Africa (DAC)",
            published=tuple(product(published, recipient)),
            types=("DACGroup",),
        ),
        "DACAllRecipients": PartyRow(
            dcid="DACAllRecipients",
            kind="total",
            published=tuple(product(published, recipient)),
            types=("DACGroup",),
        ),
        "DACCountriesTotal": PartyRow(
            dcid="DACCountriesTotal",
            kind="total",
            totals="groups/OECD.DAC",
            sums_members=False,
            published=tuple(product(published, recipient)),
            types=("DACGroup",),
        ),
        "DACAfricaUnallocated": PartyRow(
            dcid="DACAfricaUnallocated",
            kind="residual",
            party_class="residual",
            label="Africa, unallocated by country (DAC)",
            published=tuple(product(published, recipient)),
            types=("DACRecipientUnallocatedByCountry",),
        ),
    }
    assert index.totals_by_group == {
        "africa": index.parties["DACAfrica"],
        "groups/OECD.DAC": index.parties["DACCountriesTotal"],
    }
    assert index.party_types == PARTY_TYPE_KINDS


@pytest.mark.parametrize(
    ("types_by_party", "parties", "total_groups", "message"),
    [
        ({"Mystery": ("MysteryGroup",)}, None, {}, "MysteryGroup"),
        ({"Both": ("Country", "DACGroup")}, None, {}, "no single kind"),
        ({"Earth": ("Place",)}, None, {}, "no single kind"),
        ({}, frozenset({"Unread"}), {}, "no typeOf"),
        (
            {"country/FRA": ("Country",)},
            None,
            {"country/FRA": TotalGroup("europe")},
            "TOTAL_GROUPS names",
        ),
        ({"DACAfrica": ("DACGroup",)}, None, {"DACAsia": TotalGroup("asia")}, "TOTAL_GROUPS names"),
        (
            {"DACAfrica": ("DACGroup",), "country/EGY": ("Country",)},
            None,
            {"DACAfrica": TotalGroup("africa", ("country/EGY",))},
            "as residuals",
        ),
        (
            {"DACAfrica": ("DACGroup",)},
            None,
            {"DACAfrica": TotalGroup("africa", ("DACAfricaUnallocated",))},
            "as residuals",
        ),
    ],
    ids=[
        "undeclared-type",
        "two-kinds",
        "no-kind",
        "no-node",
        "group-on-a-party",
        "group-on-an-unpublished-total",
        "residual-is-a-party",
        "residual-unpublished",
    ],
)
def test_export_index_refuses_a_party_it_cannot_declare(
    types_by_party, parties, total_groups, message
):
    with pytest.raises(ExportRefused, match=message):
        _export_parties(types_by_party, parties=parties, total_groups=total_groups)


_AGENCY_TYPES = {
    "country/GBR": ("Country",),
    "country/SWE": ("Country",),
    "ForeignCommonwealthAndDevelopmentOffice": ("Organization",),
    "UKFundForAid": ("Organization",),
    "UKMinistry": ("Organization",),
    "Sida": ("Organization",),
    "Orphan": ("Organization",),
    "UnpublishedParent": ("Organization",),
}


def test_export_records_each_partys_nearest_published_parent_and_the_index_walks_it(
    tmp_path: Path,
):
    """A party's `parent` is its nearest `parentEntity` ancestor some dataset publishes: the
    chain through the unpublished UK ministry reaches `country/GBR`, and a chain ending at an
    unpublished node gives none. The index walks the parents up and down."""
    document = _export_parties(
        _AGENCY_TYPES,
        parties=frozenset(_AGENCY_TYPES) - {"UKMinistry", "UnpublishedParent"},
        parents={
            "ForeignCommonwealthAndDevelopmentOffice": ("UKMinistry",),
            "UKMinistry": ("country/GBR",),
            "UKFundForAid": ("ForeignCommonwealthAndDevelopmentOffice",),
            "Sida": ("country/SWE",),
            "Orphan": ("UnpublishedParent",),
        },
        axis="origin",
    )
    out = tmp_path / "index.json"
    out.write_text(json.dumps(document))
    index = load_index(out)

    assert {dcid: row.parent for dcid, row in index.parties.items()} == {
        "country/GBR": None,
        "country/SWE": None,
        "ForeignCommonwealthAndDevelopmentOffice": "country/GBR",
        "UKFundForAid": "ForeignCommonwealthAndDevelopmentOffice",
        "Sida": "country/SWE",
        "Orphan": None,
    }
    assert "parent" not in next(row for row in document["parties"] if row["dcid"] == "Orphan")
    assert index.party_descendants("country/GBR") == (
        "country/GBR",
        "ForeignCommonwealthAndDevelopmentOffice",
        "UKFundForAid",
    )
    assert index.party_descendants("Sida") == ("Sida",)
    assert index.party_descendants("Unknown") == ("Unknown",)
    assert index.party_ancestors("UKFundForAid") == (
        "ForeignCommonwealthAndDevelopmentOffice",
        "country/GBR",
    )
    assert index.party_ancestors("country/GBR") == ()
    assert index.party_ancestors("Unknown") == ()
    published = (_TEST_PROVENANCE,)
    assert index.party_closure("country/GBR", axis="origin", datasets=published) == (
        "ForeignCommonwealthAndDevelopmentOffice",
        "UKFundForAid",
        "country/GBR",
    )
    assert index.party_closure("country/GBR", axis="origin", datasets=("Other",)) == (
        "country/GBR",
    )
    assert index.party_closure("country/GBR", axis="destination", datasets=published) == (
        "country/GBR",
    )


@pytest.mark.parametrize(
    ("parents", "code", "rows"),
    [
        pytest.param(
            {"Sida": ("country/SWE", "country/GBR")},
            PARTY_PARENT_NOT_ONE,
            (("Sida", "country/GBR", "country/SWE"),),
            id="two-parents",
        ),
        pytest.param(
            {
                "ForeignCommonwealthAndDevelopmentOffice": ("UKMinistry",),
                "UKMinistry": ("country/GBR", "country/SWE"),
            },
            PARTY_PARENT_NOT_ONE,
            (("UKMinistry", "country/GBR", "country/SWE"),),
            id="two-parents-above-the-parties",
        ),
        pytest.param(
            {"Sida": ("Sida",)}, PARTY_PARENT_CYCLE, (("Sida", "Sida"),), id="self-parent"
        ),
        pytest.param(
            {
                "ForeignCommonwealthAndDevelopmentOffice": ("UKMinistry",),
                "UKMinistry": ("ForeignCommonwealthAndDevelopmentOffice",),
            },
            PARTY_PARENT_CYCLE,
            (
                (
                    "ForeignCommonwealthAndDevelopmentOffice",
                    "UKMinistry",
                    "ForeignCommonwealthAndDevelopmentOffice",
                ),
            ),
            id="cycle-through-an-unpublished-node",
        ),
    ],
)
def test_export_refuses_a_parent_chain_with_two_parents_or_a_cycle(parents, code, rows):
    with pytest.raises(ExportRefused) as refused:
        _export_parties(
            _AGENCY_TYPES,
            parties=frozenset(_AGENCY_TYPES) - {"UKMinistry"},
            parents=parents,
            axis="origin",
        )

    assert refused.value.code == code
    assert refused.value.rows == rows


def test_export_leaves_two_parents_and_a_cycle_that_change_no_parent_alone():
    """Two parents and a cycle above every published party give each party the parent it
    has without them, none, so the export writes the parties and refuses nothing."""
    types = {
        "Sida": ("Organization",),
        "Orphan": ("Organization",),
        "Ministry": ("Organization",),
        "Cabinet": ("Organization",),
        "Treasury": ("Organization",),
        "Crown": ("Organization",),
    }
    document = _export_parties(
        types,
        parties=frozenset({"Sida", "Orphan"}),
        parents={
            "Sida": ("Ministry",),
            "Ministry": ("Cabinet", "Treasury"),
            "Orphan": ("Crown",),
            "Crown": ("Cabinet",),
            "Cabinet": ("Crown",),
        },
        axis="origin",
    )

    assert [row.get("parent") for row in document["parties"]] == [None, None]


def test_an_export_whose_total_counts_residuals_and_claims_no_sum_does_not_load():
    document = _export_parties(
        {
            "DACAfrica": ("DACGroup",),
            "DACAfricaUnallocated": ("DACRecipientUnallocatedByCountry",),
        },
        total_groups={
            "DACAfrica": TotalGroup("africa", ("DACAfricaUnallocated",), sums_members=False)
        },
    )

    with pytest.raises(IndexFormatError, match="claims no sum"):
        parse_index(document)


def test_a_kind_override_replaces_the_kind_the_types_give(tmp_path: Path):
    document = _export_parties(
        {
            "WorldBankGroup": ("Organization",),
            "InternationalFinanceCorporation": ("Organization",),
            # Neither type is declared, and the override reads no types.
            "Mystery": ("MysteryGroup",),
        },
        kind_overrides={
            "WorldBankGroup": KindOverride("total", "IFC plus the rest of the group"),
            "Mystery": KindOverride("residual", "published beside the parties it leaves out"),
        },
        total_groups={"WorldBankGroup": TotalGroup("groups/WB")},
    )
    out = tmp_path / "index.json"
    out.write_text(json.dumps(document))

    published, recipient = (_TEST_PROVENANCE,), ("destination",)
    assert load_index(out).parties == {
        "WorldBankGroup": PartyRow(
            dcid="WorldBankGroup",
            kind="total",
            totals="groups/WB",
            published=tuple(product(published, recipient)),
            types=("Organization",),
        ),
        "InternationalFinanceCorporation": PartyRow(
            dcid="InternationalFinanceCorporation",
            kind="party",
            party_class="official",
            published=tuple(product(published, recipient)),
            types=("Organization",),
        ),
        "Mystery": PartyRow(
            dcid="Mystery",
            kind="residual",
            party_class="residual",
            published=tuple(product(published, recipient)),
            types=("MysteryGroup",),
        ),
    }


_OTHER_PROVENANCE = "provenance/OtherDataset"
_BOTH_PROVENANCES = frozenset({_TEST_PROVENANCE, _OTHER_PROVENANCE})


def test_a_kind_override_scoped_to_a_dataset_holds_there_and_nowhere_else(tmp_path: Path):
    document = _export_parties(
        {"TrustFund": ("Organization",), "Fund": ("Organization",)},
        kind_overrides={
            "TrustFund": KindOverride(
                "total",
                "Fund in the test dataset",
                datasets=frozenset({_TEST_PROVENANCE}),
                reviewed=_BOTH_PROVENANCES,
            )
        },
        axis="origin",
        published_in=_BOTH_PROVENANCES,
    )
    out = tmp_path / "index.json"
    out.write_text(json.dumps(document))

    parties = load_index(out).parties
    published, donor = tuple(sorted((_TEST_PROVENANCE, _OTHER_PROVENANCE))), ("origin",)
    assert parties["TrustFund"] == PartyRow(
        dcid="TrustFund",
        kind="party",
        party_class="official",
        published=tuple(product(published, donor)),
        dataset_kinds=((_TEST_PROVENANCE, "total"),),
        types=("Organization",),
    )
    assert [parties["TrustFund"].kind_in(dataset) for dataset in published] == ["party", "total"]
    assert parties["Fund"].dataset_kinds == ()


@pytest.mark.parametrize(
    ("datasets", "reviewed", "match"),
    [
        pytest.param(
            frozenset({"provenance/Unknown"}),
            _BOTH_PROVENANCES,
            "do not publish",
            id="unknown-dataset",
        ),
        pytest.param(frozenset(), _BOTH_PROVENANCES, "or to none", id="no-dataset"),
        pytest.param(_BOTH_PROVENANCES, _BOTH_PROVENANCES, "to every dataset", id="every-dataset"),
        pytest.param(
            frozenset({_TEST_PROVENANCE}),
            frozenset({_TEST_PROVENANCE}),
            re.escape(f"[('TrustFund', '{_OTHER_PROVENANCE}')] (party, dataset)"),
            id="dataset-not-reviewed",
        ),
    ],
)
def test_export_index_refuses_a_kind_override_scoped_to_datasets_it_cannot_name(
    datasets: frozenset[str], reviewed: frozenset[str], match: str
):
    """The last row is a dataset that started publishing the party after the override was
    reviewed: the export names the party and the dataset until a review adds it."""
    with pytest.raises(ExportRefused, match=match):
        _export_parties(
            {"TrustFund": ("Organization",)},
            kind_overrides={
                "TrustFund": KindOverride("total", "a fund", datasets=datasets, reviewed=reviewed)
            },
            published_in=_BOTH_PROVENANCES,
        )


def test_export_index_refuses_a_kind_override_naming_a_party_no_dataset_publishes():
    with pytest.raises(ExportRefused, match=r"PARTY_KIND_OVERRIDES names .*Ghost"):
        _export_parties(
            {"country/FRA": ("Country",)},
            kind_overrides={"Ghost": KindOverride("total", "named in error")},
        )


# Each organisation group a donor sum would count beside its members, with the members whose
# gross and net disbursements add to the group's in every year it reports (see the comment on
# `PARTY_KIND_OVERRIDES`).
_REVIEWED_KIND_OVERRIDES = {
    "AfricanDevelopmentBankGroup": ("AfricanDevelopmentBank", "AfricanDevelopmentFund"),
    "InterAmericanDevelopmentBankGroup": ("InterAmericanDevelopmentBank", "IDBInvest"),
    "PostcodeLotteryGroup": (
        "DutchPostcodeLottery",
        "GermanPostcodeLottery",
        "NorwegianPostcodeLottery",
        "PeoplesPostcodeLottery",
        "SwedishPostcodeLottery",
    ),
    "WorldBankGroup": (
        "InternationalDevelopmentAssociation",
        "InternationalBankForReconstructionAndDevelopment",
        "InternationalFinanceCorporation",
    ),
}


# Each IMF trust fund that equals the IMF in a dataset publishing both, with that dataset. The
# CRS publishes the trust funds and never the IMF, so there they stay parties.
_REVIEWED_DATASET_KIND_OVERRIDES = {
    "IMFConcessionalTrustFunds": ("InternationalMonetaryFund", "provenance/OECDDAC2A"),
    "IMFResilienceAndSustainabilityTrust": ("InternationalMonetaryFund", "provenance/OECDDAC2B"),
}
# The datasets each trust fund's override was reviewed against. The recorded fixture index
# predates the climate finance tables, which publish the Resilience and Sustainability Trust
# and never the IMF.
_REVIEWED_AGAINST = {
    "IMFConcessionalTrustFunds": {
        "provenance/OECDCreditorReportingSystem",
        "provenance/OECDDAC2A",
    },
    "IMFResilienceAndSustainabilityTrust": {
        "provenance/OECDCreditorReportingSystem",
        "provenance/OECDDAC2B",
        "provenance/ONEClimateFinance",
        "provenance/OECDClimateRelatedDevelopmentFinance",
    },
}


def test_party_kind_overrides_holds_only_reviewed_total_rows():
    # A row joins PARTY_KIND_OVERRIDES only after the sum check its comment describes, and is
    # added here with the members it was checked against.
    assert {
        party: (row.kind, row.datasets) for party, row in PARTY_KIND_OVERRIDES.items()
    } == dict.fromkeys(_REVIEWED_KIND_OVERRIDES, ("total", None)) | {
        party: ("total", frozenset({dataset}))
        for party, (_, dataset) in _REVIEWED_DATASET_KIND_OVERRIDES.items()
    }
    assert all(row.reason for row in PARTY_KIND_OVERRIDES.values())


@pytest.mark.parametrize(
    ("trust", "equals", "dataset"),
    [(trust, *row) for trust, row in sorted(_REVIEWED_DATASET_KIND_OVERRIDES.items())],
)
def test_the_fixture_index_reads_each_imf_trust_fund_a_total_only_beside_the_imf(
    trust: str, equals: str, dataset: str
):
    index = get_index()
    row = index.parties[trust]
    publishing = {name for name, _ in row.published}
    assert dataset in {name for name, _ in index.parties[equals].published}
    assert {name: row.kind_in(name) for name in publishing} == {
        name: "total" if name == dataset else "party" for name in publishing
    }
    assert row.kind_in("provenance/OECDCreditorReportingSystem") == "party"
    assert PARTY_KIND_OVERRIDES[trust].reviewed == _REVIEWED_AGAINST[trust]
    assert publishing <= _REVIEWED_AGAINST[trust]


@pytest.mark.parametrize(
    ("datasets", "kind"),
    [
        pytest.param(("provenance/OECDDAC2A",), "total", id="dac2a"),
        pytest.param((DAC2A_BILATERAL,), "total", id="dac2a-composite"),
        pytest.param(("provenance/OECDCreditorReportingSystem",), "party", id="crs"),
        pytest.param((), None, id="every-dataset"),
    ],
)
def test_the_fixture_index_reads_a_trust_funds_kind_within_the_readers_datasets(
    datasets: tuple[str, ...], kind: str | None
):
    """A DAC2a frame's rows carry the composite's provenance, which reads as DAC2A. Over every
    dataset that publishes the fund there are two kinds."""
    assert get_index().parties["IMFConcessionalTrustFunds"].kind_over("origin", datasets) == kind


def test_a_party_takes_no_kind_over_datasets_that_do_not_publish_it_on_the_readers_axis():
    """A hypothetical fund is a donor only in the CRS and a total recipient only in DAC2A. A
    donor read over DAC2A finds no donor there and borrows no kind from the CRS."""
    row = PartyRow(
        dcid="TrustFund",
        kind="party",
        published=(
            ("provenance/OECDCreditorReportingSystem", "origin"),
            ("provenance/OECDDAC2A", "destination"),
        ),
        dataset_kinds=(("provenance/OECDDAC2A", "total"),),
    )
    assert row.kinds_over("origin", ("provenance/OECDDAC2A",)) == frozenset()
    assert row.kind_over("destination", (DAC2A_BILATERAL,)) == "total"


def test_every_fixture_party_takes_one_kind_under_each_provenance_publishing_it():
    assert unkinded_reads(get_index().parties.values()) == []


def test_export_index_refuses_a_party_whose_kind_a_composites_tables_disagree_on():
    crs, imputed = provenance_datasets(CRS_INCLUSIVE)
    with pytest.raises(ExportRefused) as refused:
        _export_parties(
            {"TrustFund": ("Organization",)},
            kind_overrides={
                "TrustFund": KindOverride(
                    "total",
                    "a fund",
                    datasets=frozenset({imputed}),
                    reviewed=frozenset({crs, imputed}),
                )
            },
            axis="origin",
            published_in=frozenset({crs, imputed}),
        )
    assert (refused.value.code, refused.value.rows) == (
        PARTY_KIND_UNRESOLVED,
        (("TrustFund", "origin", CRS_INCLUSIVE), ("TrustFund", "any", CRS_INCLUSIVE)),
    )


@pytest.mark.parametrize(("group", "members"), sorted(_REVIEWED_KIND_OVERRIDES.items()))
def test_the_fixture_index_carries_each_reviewed_kind_override(group: str, members: tuple[str]):
    index = get_index()
    assert (index.parties[group].kind, index.parties[group].totals) == ("total", None)
    # The five national lotteries are private providers; every other member is official.
    assert {
        member: (index.parties[member].kind, index.parties[member].party_class)
        for member in members
    } == {
        member: ("party", "private" if member in PRIVATE_PROVIDERS.values() else "official")
        for member in members
    }


_AFRICA_RESIDUALS = (
    "DACAfricaUnallocated",
    "DACEasternAfricaUnallocated",
    "DACMiddleAfricaUnallocated",
    "DACNorthOfSaharaUnallocated",
    "DACSouthOfSaharaUnallocated",
    "DACSouthernAfricaUnallocated",
    "DACWesternAfricaUnallocated",
)
_AMERICA_RESIDUALS = (
    "DACAmericaUnallocated",
    "DACCaribbeanAndCentralAmericaUnallocated",
    "DACCaribbeanUnallocated",
    "DACCentralAmericaUnallocated",
    "DACSouthAmericaUnallocated",
)
_OCEANIA_RESIDUALS = (
    "DACMelanesiaUnallocated",
    "DACMicronesiaUnallocated",
    "DACOceaniaUnallocated",
    "DACPolynesiaUnallocated",
)
_ASIA_RESIDUALS = (
    "DACAsiaUnallocated",
    "DACCentralAsiaUnallocated",
    "DACFarEastAsiaUnallocated",
    "DACMekongDeltaProject",
    "DACMiddleEastUnallocated",
    "DACSouthAndCentralAsiaUnallocated",
    "DACSouthAsiaUnallocated",
)
_SOUTH_OF_SAHARA_RESIDUALS = (
    "DACEasternAfricaUnallocated",
    "DACMiddleAfricaUnallocated",
    "DACSouthOfSaharaUnallocated",
    "DACSouthernAfricaUnallocated",
    "DACWesternAfricaUnallocated",
)
_DAC_REGION = "groups/OECD.DAC.Region."
_REVIEWED_TOTAL_GROUPS = {
    "DACAfrica": TotalGroup("africa", _AFRICA_RESIDUALS),
    "DACAmerica": TotalGroup("undata-geo/G00134000", _AMERICA_RESIDUALS),
    "DACAsia": TotalGroup(f"{_DAC_REGION}Asia", _ASIA_RESIDUALS),
    "DACCaribbean": TotalGroup("Caribbean", ("DACCaribbeanUnallocated",)),
    "DACCaribbeanAndCentralAmerica": TotalGroup(
        f"{_DAC_REGION}CaribbeanAndCentralAmerica",
        (
            "DACCaribbeanAndCentralAmericaUnallocated",
            "DACCaribbeanUnallocated",
            "DACCentralAmericaUnallocated",
        ),
    ),
    "DACCentralAmerica": TotalGroup("CentralAmerica", ("DACCentralAmericaUnallocated",)),
    "DACCountriesTotal": TotalGroup("groups/OECD.DAC", sums_members=False, declares_providers=True),
    "DACEasternAfrica": TotalGroup(f"{_DAC_REGION}EasternAfrica", ("DACEasternAfricaUnallocated",)),
    "DACEurope": TotalGroup(
        f"{_DAC_REGION}Europe", ("DACEuropeUnallocated", "DACExYugoslaviaUnallocated")
    ),
    "DACFarEastAsia": TotalGroup(
        f"{_DAC_REGION}FarEastAsia", ("DACFarEastAsiaUnallocated", "DACMekongDeltaProject")
    ),
    "DACMelanesia": TotalGroup("Melanesia", ("DACMelanesiaUnallocated",)),
    "DACMicronesia": TotalGroup("Micronesia", ("DACMicronesiaUnallocated",)),
    "DACMiddleAfrica": TotalGroup(f"{_DAC_REGION}MiddleAfrica", ("DACMiddleAfricaUnallocated",)),
    "DACMiddleEast": TotalGroup(f"{_DAC_REGION}MiddleEast", ("DACMiddleEastUnallocated",)),
    "DACNonDACCountries": TotalGroup("groups/OECD.NonDAC"),
    "DACNorthOfSahara": TotalGroup(f"{_DAC_REGION}NorthOfSahara", ("DACNorthOfSaharaUnallocated",)),
    "DACOceania": TotalGroup("oceania", _OCEANIA_RESIDUALS),
    "DACPolynesia": TotalGroup("Polynesia", ("DACPolynesiaUnallocated",)),
    "DACSouthAmerica": TotalGroup(f"{_DAC_REGION}SouthAmerica", ("DACSouthAmericaUnallocated",)),
    "DACSouthAndCentralAsia": TotalGroup(
        f"{_DAC_REGION}SouthAndCentralAsia",
        (
            "DACCentralAsiaUnallocated",
            "DACSouthAndCentralAsiaUnallocated",
            "DACSouthAsiaUnallocated",
        ),
    ),
    "DACSouthOfSahara": TotalGroup(f"{_DAC_REGION}SouthOfSahara", _SOUTH_OF_SAHARA_RESIDUALS),
    "DACSouthernAfrica": TotalGroup("SouthernAfrica", ("DACSouthernAfricaUnallocated",)),
    "DACWesternAfrica": TotalGroup(f"{_DAC_REGION}WesternAfrica", ("DACWesternAfricaUnallocated",)),
    "GroupOfSeven": TotalGroup("GroupOfSeven"),
    "UNLandlockedDevelopingCountries": TotalGroup("groups/UN.LLDC"),
    "UNLeastDevelopedCountries": TotalGroup("groups/UN.LDC"),
    "WorldBankHighIncome": TotalGroup("groups/WB.IncomeGroup.High"),
    "WorldBankLowIncome": TotalGroup("groups/WB.IncomeGroup.Low"),
}


def test_total_groups_holds_only_reviewed_rows():
    # A row joins TOTAL_GROUPS only after the sum check its comment describes, and is added here.
    assert dict(TOTAL_GROUPS) == _REVIEWED_TOTAL_GROUPS


@pytest.mark.parametrize(("party", "total"), sorted(_REVIEWED_TOTAL_GROUPS.items()))
def test_the_fixture_index_carries_each_reviewed_total_group(party: str, total: TotalGroup):
    index = get_index()
    row = index.parties[party]
    assert (row.kind, row.totals, row.residuals, row.sums_members) == (
        "total",
        total.group,
        total.residuals,
        total.sums_members,
    )
    assert index.totals_by_group[total.group] == row
    assert {index.parties[residual].kind for residual in total.residuals} <= {"residual"}
    assert all(index.parties[residual].published for residual in total.residuals)


@pytest.mark.parametrize(
    ("party", "kind", "axis"),
    [
        ("WorldBankSubSaharanAfricaExcludingHighIncome", "total", "destination"),
        ("WorldBankIDATotal", "total", "destination"),
        ("IDSBondholders", "residual", "origin"),
        ("EUROFIMA", "party", "origin"),
    ],
)
def test_the_fixture_index_declares_the_ids_parties(party: str, kind: str, axis: str):
    """IDS is a listed dataset, outside `DATASETS`, and its debtors and creditors still need
    a kind for a sum across them."""
    row = get_index().parties[party]
    assert (row.kind, row.published) == (
        kind,
        (("provenance/WorldBankInternationalDebtStatistics", axis),),
    )


def test_the_fixture_index_declares_the_exporters_party_types():
    index = get_index()
    assert index.party_types == PARTY_TYPE_KINDS
    assert index.parties


# --- Private providers ---


def test_a_listed_private_provider_takes_the_class_private(tmp_path: Path):
    document = _export_parties(
        {"GatesFoundation": ("Organization",), "WorldBank": ("Organization",)},
        dac_codes={"GatesFoundation": ("1601",), "WorldBank": ("1011",)},
        private_providers={1601: "GatesFoundation"},
        axis="origin",
    )
    out = tmp_path / "index.json"
    out.write_text(json.dumps(document))

    parties = load_index(out).parties
    assert {dcid: (row.kind, row.party_class) for dcid, row in parties.items()} == {
        "GatesFoundation": ("party", "private"),
        "WorldBank": ("party", "official"),
    }


@pytest.mark.parametrize(
    ("types_by_party", "dac_codes", "private_providers", "kind_overrides", "message"),
    [
        pytest.param(
            {"GatesFoundation": ("Organization",), "SomeNewFoundation": ("Organization",)},
            {"GatesFoundation": ("1601",), "SomeNewFoundation": ("1607",)},
            {1601: "GatesFoundation"},
            {},
            r"do(?:es)? not list.*1607",
            id="unlisted-party-with-a-private-code",
        ),
        pytest.param(
            {"GatesFoundation": ("Organization",), "SomeNewFoundation": ("Organization",)},
            {"GatesFoundation": ("1601",), "SomeNewFoundation": ("1607",)},
            {1601: "GatesFoundation", 1607: "GatesFoundation"},
            {},
            r"different party.*1607",
            id="listed-code-names-another-dcid",
        ),
        pytest.param(
            {"GatesFoundation": ("Organization",)},
            {"GatesFoundation": ("1602",)},
            {1601: "GatesFoundation"},
            {},
            r"different party.*1601",
            id="listed-party-does-not-carry-its-code",
        ),
        pytest.param(
            {"GatesFoundation": ("Organization",)},
            {"GatesFoundation": ("1601",)},
            {1601: "GatesFoundation"},
            {"GatesFoundation": KindOverride("total", "named in error")},
            "both name",
            id="listed-party-with-a-kind-override",
        ),
        pytest.param(
            {"GatesFoundation": ("DACGroup",)},
            {"GatesFoundation": ("1601",)},
            {1601: "GatesFoundation"},
            {},
            "only a party can be private",
            id="listed-party-the-types-make-a-total",
        ),
    ],
)
def test_export_index_refuses_a_private_provider_table_the_graph_contradicts(
    types_by_party, dac_codes, private_providers, kind_overrides, message
):
    with pytest.raises(ExportRefused, match=message):
        _export_parties(
            types_by_party,
            dac_codes=dac_codes,
            private_providers=private_providers,
            kind_overrides=kind_overrides,
            axis="origin",
        )


@pytest.mark.parametrize(
    ("types_by_party", "dac_codes", "private_providers", "kind", "party_class"),
    [
        pytest.param({"Canada": ("Country",)}, {}, {}, "party", "official", id="official-party"),
        pytest.param(
            {"GatesFoundation": ("Organization",)},
            {"GatesFoundation": ("1601",)},
            {1601: "GatesFoundation"},
            "party",
            "private",
            id="private-party",
        ),
        pytest.param(
            {"DACAfricaUnallocated": ("DACRecipientUnallocatedByCountry",)},
            {},
            {},
            "residual",
            "residual",
            id="residual",
        ),
        pytest.param({"DACAllRecipients": ("DACGroup",)}, {}, {}, "total", None, id="total"),
    ],
)
def test_export_index_lists_a_party_of_any_class_on_both_axes(
    types_by_party, dac_codes, private_providers, kind, party_class
):
    """Each row lists the `(dataset, axis)` pairs that publish it, which readers ask
    (`PartyRow.publishes`), so a party of any class may stand on both axes."""
    document = _export_parties(
        types_by_party,
        dac_codes=dac_codes,
        private_providers=private_providers,
        axes=frozenset({"origin", "destination"}),
    )
    assert [(row["kind"], row["party_class"], row["published"]) for row in document["parties"]] == [
        (
            kind,
            party_class,
            [
                {"dataset": _TEST_PROVENANCE, "axis": "destination"},
                {"dataset": _TEST_PROVENANCE, "axis": "origin"},
            ],
        )
    ]


def test_a_private_code_on_a_recipient_is_no_donor_to_list():
    document = _export_parties(
        {"SomeRecipient": ("Country",)}, dac_codes={"SomeRecipient": ("1607",)}, axis="destination"
    )
    assert [(row["kind"], row["party_class"]) for row in document["parties"]] == [
        ("party", "official")
    ]


# The OECD donor codes 1601 to 1650 marked `Private donor` in the donor code list, with the party
# each names in the graph. Two codes name no published party: 1645 (no node) and 1649
# (`NovoNordiskFoundation`, a node no dataset publishes).
_REVIEWED_PRIVATE_PROVIDERS = {
    1601: "GatesFoundation",
    1602: "DutchPostcodeLottery",
    1603: "SwedishPostcodeLottery",
    1604: "PeoplesPostcodeLottery",
    1605: "MetLifeFoundation",
    1606: "MastercardFoundation",
    1608: "IKEAFoundation",
    1609: "VanLeerFoundation",
    1610: "MAVAFoundation",
    1611: "OakFoundation",
    1612: "HAndMFoundation",
    1613: "LaudesFoundation",
    1614: "ComicRelief",
    1615: "ChildrensInvestmentFundFoundation",
    1616: "GatsbyFoundation",
    1617: "ConradNHiltonFoundation",
    1618: "DavidAndLucilePackardFoundation",
    1619: "JohnDAndCatherineTMacArthurFoundation",
    1620: "AndrewCarnegieFoundation",
    1621: "MichaelAndSusanDellFoundation",
    1622: "OmidyarNetwork",
    1623: "RockefellerFoundation",
    1624: "WilliamAndFloraHewlettFoundation",
    1625: "ArcusFoundation",
    1626: "GordonAndBettyMooreFoundation",
    1627: "FordFoundation",
    1628: "WellcomeTrust",
    1629: "UBSOptimusFoundation",
    1630: "WorldDiabetesFoundation",
    1631: "McKnightFoundation",
    1632: "CitiFoundation",
    1633: "LEGOFoundation",
    1634: "NorwegianPostcodeLottery",
    1636: "JacobsFoundation",
    1637: "Arcadia",
    1638: "MargaretACargillFoundation",
    1639: "LaCaixaFoundation",
    1640: "BloombergPhilanthropies",
    1641: "SusanThompsonBuffettFoundation",
    1642: "HowardGBuffettFoundation",
    1643: "OpenSocietyFoundations",
    1644: "FondationBotnar",
    1646: "BezosEarthFund",
    1647: "GermanPostcodeLottery",
    1648: "LeonaMAndHarryBHelmsleyCharitableTrust",
    1650: "GoodVenturesFoundation",
}


def test_private_providers_holds_only_reviewed_rows():
    # A code joins PRIVATE_PROVIDERS only after its OECD `Private donor` row is read against the
    # party the graph gives that code, and is added here.
    assert dict(PRIVATE_PROVIDERS) == _REVIEWED_PRIVATE_PROVIDERS
    assert set(PRIVATE_PROVIDERS) <= set(range(1601, 1651))


def test_the_fixture_index_makes_exactly_the_listed_providers_private():
    index = get_index()
    classes = {(row.kind, row.party_class) for row in index.parties.values()}
    private = {dcid for dcid, row in index.parties.items() if row.party_class == "private"}
    assert private - {"DACPrivateDonors"} == set(_REVIEWED_PRIVATE_PROVIDERS.values())
    assert all(index.parties[dcid].sole_axis() == "origin" for dcid in private)
    # Every other party is official, and every residual reads residual.
    assert classes == {
        ("party", "official"),
        ("party", "private"),
        ("total", None),
        ("total", "official"),
        ("total", "private"),
        ("residual", "residual"),
    }


# --- Whole-population totals ---

_OFFICIAL_AND_PRIVATE = {
    "DACOfficialDonors": ("DACGroup",),
    "DACPrivateDonors": ("DACGroup",),
}
_OTHER = "provenance/OtherDataset"
_BOTH = frozenset({_TEST_PROVENANCE, _OTHER})


def _window(*covers: PartyClass, first_year: int | None = None) -> WholeWindow:
    return WholeWindow(covers, first_year)


def test_the_declared_whole_totals_mark_no_table_of_a_composite_of_several_tables():
    """The export reads this before the graph, so a declaration edit fails here first."""
    check_composite_whole_totals(WHOLE_POPULATION_TOTALS)


def test_export_index_refuses_a_whole_total_marked_in_a_table_of_a_composite_of_several():
    crs, imputed = provenance_datasets(CRS_INCLUSIVE)
    with pytest.raises(ExportRefused) as refused:
        _export_parties(
            {"DACOfficialDonors": ("DACGroup",)},
            whole_totals={
                "DACOfficialDonors": WholePopulationTotal("origin", {crs: _window("official")}, "a")
            },
            axis="origin",
            published_in=frozenset({crs, imputed}),
        )
    assert (refused.value.code, refused.value.rows) == (
        WHOLE_MARKER_IN_COMPOSITE,
        (("DACOfficialDonors", crs, CRS_INCLUSIVE),),
    )


def test_a_whole_total_carries_one_marker_per_named_dataset_and_a_set_joins_two(tmp_path: Path):
    document = _export_parties(
        {**_OFFICIAL_AND_PRIVATE, "DACMultilaterals": ("DACGroup",)},
        whole_totals={
            "DACOfficialDonors": WholePopulationTotal(
                "origin",
                {
                    _TEST_PROVENANCE: _window("official", first_year=1960),
                    _OTHER: _window("official"),
                },
                "a",
            ),
            "DACPrivateDonors": WholePopulationTotal(
                "origin", {_TEST_PROVENANCE: _window("private")}, "b"
            ),
        },
        whole_total_sets=(
            WholeTotalSet("all donors including private", "origin", tuple(_OFFICIAL_AND_PRIVATE)),
        ),
        axis="origin",
        published_in=_BOTH,
    )
    out = tmp_path / "index.json"
    out.write_text(json.dumps(document))

    index = load_index(out)
    assert {dcid: (row.party_class, row.whole) for dcid, row in index.parties.items()} == {
        "DACOfficialDonors": (
            "official",
            (
                WholeMarker(_OTHER, ("official",)),
                WholeMarker(_TEST_PROVENANCE, ("official",), (1960, 2024)),
            ),
        ),
        "DACPrivateDonors": ("private", (WholeMarker(_TEST_PROVENANCE, ("private",)),)),
        "DACMultilaterals": (None, ()),
    }
    assert index.whole_total_sets == (
        WholeTotalSet("all donors including private", "origin", tuple(_OFFICIAL_AND_PRIVATE)),
    )
    # A row outside the table carries no key, and a marker without a window carries no `years`.
    rows = {row["dcid"]: row for row in document["parties"]}
    assert "whole" not in rows["DACMultilaterals"]
    assert rows["DACPrivateDonors"]["whole"] == [
        {"dataset": _TEST_PROVENANCE, "covers": ["private"]}
    ]


@pytest.mark.parametrize(
    ("published_years", "window"),
    [
        pytest.param((1960, 2024), (1984, 2024), id="last-published-year-ends-the-window"),
        pytest.param((1960, 2025), (1984, 2025), id="a-later-published-year-extends-the-window"),
    ],
)
def test_a_dataset_the_whole_row_leaves_out_reads_the_total_as_ordinary(
    tmp_path: Path, published_years, window
):
    document = _export_parties(
        {"DACAllRecipients": ("DACGroup",)},
        whole_totals={
            "DACAllRecipients": WholePopulationTotal(
                "destination",
                {_TEST_PROVENANCE: _window("official", "residual", first_year=1984)},
                "a",
            )
        },
        published_in=_BOTH,
        published_years=published_years,
    )
    out = tmp_path / "index.json"
    out.write_text(json.dumps(document))

    row = load_index(out).parties["DACAllRecipients"]
    assert row.party_class is None
    assert row.marker(_TEST_PROVENANCE) == WholeMarker(
        _TEST_PROVENANCE, ("official", "residual"), window
    )
    assert row.marker(_OTHER) is None


_ORIGIN_TOTAL = {_TEST_PROVENANCE: WholeWindow(("official",))}


@pytest.mark.parametrize(
    ("types_by_party", "whole_totals", "axis", "message"),
    [
        pytest.param(
            {"country/FRA": ("Country",)},
            {"country/FRA": WholePopulationTotal("origin", _ORIGIN_TOTAL, "a")},
            "origin",
            "publishes as a total",
            id="whole-row-on-a-party",
        ),
        pytest.param(
            _OFFICIAL_AND_PRIVATE,
            {"DACOfficialDonors": WholePopulationTotal("origin", _ORIGIN_TOTAL, "a")},
            "destination",
            "publish it on",
            id="whole-row-on-another-axis",
        ),
        pytest.param(
            _OFFICIAL_AND_PRIVATE,
            {
                "DACOfficialDonors": WholePopulationTotal(
                    "origin", {_OTHER: _window("official")}, "a"
                )
            },
            "origin",
            "do not publish it",
            id="dataset-named-for-a-party-it-does-not-publish",
        ),
        pytest.param(
            _OFFICIAL_AND_PRIVATE,
            {"DACGhost": WholePopulationTotal("origin", _ORIGIN_TOTAL, "a")},
            "origin",
            "publishes as a total",
            id="whole-row-on-an-unpublished-party",
        ),
        pytest.param(
            _OFFICIAL_AND_PRIVATE,
            {"DACOfficialDonors": WholePopulationTotal("origin", _ORIGIN_TOTAL, "")},
            "origin",
            "no reason",
            id="whole-row-without-a-reason",
        ),
        pytest.param(
            _OFFICIAL_AND_PRIVATE,
            {"DACOfficialDonors": WholePopulationTotal("origin", {}, "a")},
            "origin",
            "names no dataset",
            id="whole-row-without-a-dataset",
        ),
        pytest.param(
            _OFFICIAL_AND_PRIVATE,
            {
                "DACOfficialDonors": WholePopulationTotal(
                    "origin", {_TEST_PROVENANCE: _window("official", first_year=2025)}, "a"
                )
            },
            "origin",
            "outside the years",
            id="window-starting-after-the-last-published-year",
        ),
        pytest.param(
            _OFFICIAL_AND_PRIVATE,
            {
                "DACOfficialDonors": WholePopulationTotal(
                    "origin", {_TEST_PROVENANCE: _window("official", first_year=1950)}, "a"
                )
            },
            "origin",
            "outside the years",
            id="window-starting-before-the-first-published-year",
        ),
    ],
)
def test_export_index_refuses_a_whole_total_row_it_cannot_stand_behind(
    types_by_party, whole_totals, axis, message
):
    with pytest.raises(ExportRefused, match=message):
        _export_parties(types_by_party, whole_totals=whole_totals, axis=axis)


@pytest.mark.parametrize(
    ("types_by_party", "whole_totals", "whole_total_sets", "message"),
    [
        pytest.param(
            _OFFICIAL_AND_PRIVATE,
            {
                "DACOfficialDonors": WholePopulationTotal("origin", _ORIGIN_TOTAL, "a"),
                "DACPrivateDonors": WholePopulationTotal(
                    "origin", {_TEST_PROVENANCE: _window("official", "private")}, "b"
                ),
            },
            (),
            "both cover",
            id="overlapping-markers",
        ),
        pytest.param(
            _OFFICIAL_AND_PRIVATE,
            {
                "DACOfficialDonors": WholePopulationTotal(
                    "origin", {_TEST_PROVENANCE: _window("total")}, "a"
                )
            },
            (),
            "outside",
            id="whole-row-holding-a-total",
        ),
        pytest.param(
            {**_OFFICIAL_AND_PRIVATE, "DACMultilaterals": ("DACGroup",)},
            {"DACOfficialDonors": WholePopulationTotal("origin", _ORIGIN_TOTAL, "a")},
            (WholeTotalSet("both", "origin", ("DACOfficialDonors", "DACMultilaterals")),),
            "no whole total",
            id="set-naming-a-total-that-holds-no-population",
        ),
    ],
)
def test_a_whole_total_document_the_loader_refuses(
    types_by_party, whole_totals, whole_total_sets, message
):
    # The export writes these rows; the release gate refuses the part where it loads it.
    document = _export_parties(
        types_by_party,
        whole_totals=whole_totals,
        whole_total_sets=whole_total_sets,
        axis="origin",
    )

    with pytest.raises(IndexFormatError, match=message):
        parse_index(document)


_DAC2A = "provenance/OECDDAC2A"
_DAC2B = "provenance/OECDDAC2B"
# Each whole-population total with the markers its composition checks gave, as reviewed against
# the comment on `WHOLE_POPULATION_TOTALS`: the axis, then each dataset's classes and window. The
# fixture index ends DACAllRecipients' window in the last year its coverage build publishes it.
_REVIEWED_WHOLE_TOTALS = {
    "DACAllRecipients": ("destination", {_DAC2A: (("official", "residual"), (1984, 2025))}),
    "DACOfficialDonors": (
        "origin",
        {_DAC2A: (("official",), None), _DAC2B: (("official",), None)},
    ),
    "DACPrivateDonors": ("origin", {_DAC2A: (("private",), None)}),
}
_REVIEWED_WHOLE_CLASSES = {
    "DACAllRecipients": None,
    "DACOfficialDonors": "official",
    "DACPrivateDonors": "private",
}
_REVIEWED_WHOLE_TOTAL_SETS = (
    WholeTotalSet(
        "all donors including private", "origin", ("DACOfficialDonors", "DACPrivateDonors")
    ),
    WholeTotalSet("all donors", "origin", ("DACOfficialDonors", "DACPrivateDonors")),
    WholeTotalSet("every donor", "origin", ("DACOfficialDonors", "DACPrivateDonors")),
)


def test_whole_population_totals_holds_only_reviewed_rows():
    # A row joins WHOLE_POPULATION_TOTALS only after the composition check its comment describes,
    # and is added here. DACAllRecipients names DAC2A alone: DAC2B fails the check.
    # The declaration states a window's first year, and the export ends it in the last year the
    # dataset publishes the total.
    assert {
        dcid: (row.axis, {d: (w.covers, w.first_year) for d, w in row.datasets.items()})
        for dcid, row in WHOLE_POPULATION_TOTALS.items()
    } == {
        dcid: (axis, {d: (covers, years and years[0]) for d, (covers, years) in datasets.items()})
        for dcid, (axis, datasets) in _REVIEWED_WHOLE_TOTALS.items()
    }
    assert all(row.reason for row in WHOLE_POPULATION_TOTALS.values())
    assert tuple(WHOLE_TOTAL_SETS) == _REVIEWED_WHOLE_TOTAL_SETS


def test_the_fixture_index_carries_each_reviewed_whole_total():
    index = get_index()
    for dcid, (axis, datasets) in _REVIEWED_WHOLE_TOTALS.items():
        row = index.parties[dcid]
        assert (row.kind, row.party_class, row.sole_axis()) == (
            "total",
            _REVIEWED_WHOLE_CLASSES[dcid],
            axis,
        )
        assert row.whole == tuple(
            WholeMarker(dataset, covers, years)
            for dataset, (covers, years) in sorted(datasets.items())
        )
    assert {dcid for dcid, row in index.parties.items() if row.whole} == set(_REVIEWED_WHOLE_TOTALS)
    assert index.parties["DACAllRecipients"].marker(_DAC2B) is None
    assert tuple(index.whole_total_sets) == _REVIEWED_WHOLE_TOTAL_SETS


def _closure_row(dcid: str, kind: PartyKind, parent: str | None = None) -> PartyRow:
    return PartyRow(
        dcid=dcid,
        kind=kind,
        party_class={"party": "official", "residual": "residual", "total": None}[kind],
        published=((_TEST_PROVENANCE, "origin"),),
        parent=parent,
    )


def test_a_party_closure_reads_no_total_and_no_total_or_residual_below_it():
    """A total holds its members, so binding it reads it alone, and a total or residual
    below a bound party would count members it already reads, so the closure leaves it out."""
    index = CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="https://fake.example",
            exported_at="2026-09-15T00:00:00Z",
            code_counts={},
            statvar_shape_counts={},
            content_hash="",
        ),
        declarations=(),
        codes=(),
        statvars=(),
        parties=(
            _closure_row("WorldBankGroup", "total"),
            _closure_row("IDA", "party", parent="WorldBankGroup"),
            _closure_row("IBRD", "party", parent="WorldBankGroup"),
            _closure_row("country/GBR", "party"),
            _closure_row("FCDO", "party", parent="country/GBR"),
            _closure_row("UKAgenciesTotal", "total", parent="country/GBR"),
            _closure_row("UKUnallocated", "residual", parent="country/GBR"),
        ),
    )
    published = (_TEST_PROVENANCE,)

    assert index.party_closure("WorldBankGroup", axis="origin", datasets=published) == (
        "WorldBankGroup",
    )
    assert index.party_closure("country/GBR", axis="origin", datasets=published) == (
        "FCDO",
        "country/GBR",
    )
