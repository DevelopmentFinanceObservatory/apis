"""A small fake graph shaped like the dev graph's schema, and a code index naming it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_data_tools.datacommons.graph.wire.records import ArcSubject, ArcTarget
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import IndexStamp, StatVarRow
from tests.apis.graph.conftest import FakeGraphNodeReader
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

DFO = "provenance/DFOOntology"
SCHEMA = "dc/base/Schema"

CATALOGUE = FakeCatalogue()
"""A catalogue whose provenance table lists none of the fixture's provenances, as the served
catalogue lists none of the ontology's, so each takes its origin from its prefix."""

# Each term: (kind, declaring provenances).
TERMS: dict[str, tuple[str, tuple[str, ...]]] = {
    "FinancingEvent": ("Class", (DFO,)),
    "FinancialFlow": ("Class", (DFO,)),
    "CRSPurposeCodeEnum": ("Class", (DFO,)),
    "FinancingPurposeEnum": ("Class", (DFO,)),
    "EconomicActivity": ("Class", (SCHEMA,)),
    "Intangible": ("Class", (SCHEMA,)),
    "Thing": ("Class", (SCHEMA,)),
    "Enumeration": ("Class", (SCHEMA,)),
    "GenderType": ("Class", (SCHEMA,)),
    "UnusedBaseClass": ("Class", (SCHEMA,)),
    "crsPurpose": ("Property", (DFO,)),
    "grantEquivalent": ("Property", (DFO,)),
    "beneficiaryGender": ("Property", (DFO,)),
    "amount": ("Property", (SCHEMA,)),
    "financingRecipient": ("Property", (SCHEMA,)),
    "unusedBaseProperty": ("Property", (SCHEMA,)),
    "educationalAttainment": (
        "Property",
        ("dc/base/BLS_CPS", "dc/base/Census", "dc/base/Schema", "dc/base/WorldBank"),
    ),
}

NAMES = {"crsPurpose": "CRS purpose", "educationalAttainment": "Educational attainment"}
"""Listing names; every other term's listing name is its own dcid."""

NODES: dict[str, dict[str, tuple[str, ...]]] = {
    "FinancingEvent": {"typeOf": ("Class",), "subClassOf": ("EconomicActivity",)},
    "FinancialFlow": {"typeOf": ("Class",), "subClassOf": ("FinancingEvent",)},
    "EconomicActivity": {"typeOf": ("Class",), "subClassOf": ("Intangible",)},
    "Intangible": {"typeOf": ("Class",), "subClassOf": ("Thing",)},
    "Thing": {"typeOf": ("Class",)},
    "Enumeration": {"typeOf": ("Class",), "subClassOf": ("Intangible",)},
    "CRSPurposeCodeEnum": {"typeOf": ("Class",), "subClassOf": ("FinancingPurposeEnum",)},
    "FinancingPurposeEnum": {"typeOf": ("Class",), "subClassOf": ("Enumeration",)},
    "GenderType": {"typeOf": ("Class",), "subClassOf": ("Enumeration",)},
    "UnusedBaseClass": {"typeOf": ("Class",), "subClassOf": ("Thing",)},
    "crsPurpose": {
        "typeOf": ("Property",),
        "name": ("CRS purpose", "crsPurpose", "Crs purpose"),
        "description": ("The CRS purpose code of a flow.",),
        "alternateName": ("purpose", "CRS sector"),
        "domainIncludes": ("FinancingEvent",),
        "rangeIncludes": ("CRSPurposeCodeEnum",),
    },
    "grantEquivalent": {
        "typeOf": ("Property",),
        "domainIncludes": ("FinancialFlow",),
        "rangeIncludes": ("Number",),
    },
    "beneficiaryGender": {"typeOf": ("Property",), "domainIncludes": ("FinancialFlow",)},
    "amount": {"typeOf": ("Property",), "rangeIncludes": ("Quantity",)},
    "Quantity": {"typeOf": ("Class",)},
    "financingRecipient": {"typeOf": ("Property",)},
    "unusedBaseProperty": {"typeOf": ("Property",)},
    "educationalAttainment": {"typeOf": ("Property",)},
    "measuredValue": {"typeOf": ("StatType",)},
    "CRSPurposeCode120": {
        "typeOf": ("CRSPurposeCodeEnum",),
        "name": ("Education",),
        "classificationCode": ("120",),
    },
    "CRSPurposeCode12220": {
        "typeOf": ("CRSPurposeCodeEnum",),
        "name": ("Basic health care",),
        "specializationOf": ("CRSPurposeCode120",),
        "classificationCode": ("12220",),
    },
    "Female": {"typeOf": ("GenderType",)},
    "Male": {"typeOf": ("GenderType",)},
}

CRS_MEMBERS = (
    ArcSubject(
        dcid="CRSPurposeCode12220",
        names=("Basic health care",),
        provenances=(DFO,),
    ),
    ArcSubject(
        dcid="CRSPurposeCode120",
        names=("Education",),
        provenances=(DFO,),
    ),
)

GENDER_MEMBERS = tuple(
    ArcSubject(dcid=dcid, names=(dcid,), provenances=(SCHEMA,)) for dcid in ("Female", "Male")
)

TYPE_PROVENANCES: dict[str, tuple[str, ...]] = {
    "CRSPurposeCode120": (DFO,),
    "CRSPurposeCode12220": (DFO,),
    "Female": ("dc/base/Census",),
}
"""The provenances declaring a node's `typeOf` arcs where they differ from its term listing's,
or from `SCHEMA` for a node that is not a term."""

STAMP = IndexStamp(
    graph_endpoint="test",
    code_counts={},
    statvar_shape_counts={},
    content_hash="test",
)


def index_row(dcid: str, constraints: Mapping[str, str]) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type="FinancialFlow",
        measured_property="amount",
        stat_type="measuredValue",
        measurement_qualifier=None,
        measurement_denominator=None,
        observation_properties=("financingRecipient",),
        constraint_properties=constraints,
    )


def index_of(*rows: StatVarRow, stamp: IndexStamp = STAMP) -> CodeIndex:
    return CodeIndex(stamp=stamp, declarations=(), codes=(), statvars=rows)


INDEX = index_of(
    index_row(
        "Amount_CRS12220_Female",
        {"crsPurpose": "CRSPurposeCode12220", "beneficiaryGender": "Female"},
    )
)


def listing(kind: str, terms: Mapping[str, tuple[str, tuple[str, ...]]]) -> list[ArcSubject]:
    return [
        ArcSubject(dcid=dcid, names=(NAMES.get(dcid, dcid),), provenances=provenances)
        for dcid, (term_kind, provenances) in terms.items()
        if term_kind == kind
    ]


def arc_subjects(
    *,
    terms: Mapping[str, tuple[str, tuple[str, ...]]] = TERMS,
    members: Sequence[ArcSubject] = CRS_MEMBERS,
) -> dict[tuple[str, str], Sequence[ArcSubject]]:
    """The reverse `typeOf` subjects of the two listings and the two enumerations."""
    return {
        ("Class", "typeOf"): listing("Class", terms),
        ("Property", "typeOf"): listing("Property", terms),
        ("CRSPurposeCodeEnum", "typeOf"): members,
        ("GenderType", "typeOf"): GENDER_MEMBERS,
    }


def subclass_subjects(
    nodes: Mapping[str, Mapping[str, tuple[str, ...]]],
    terms: Mapping[str, tuple[str, tuple[str, ...]]] = TERMS,
) -> dict[tuple[str, str], list[ArcSubject]]:
    """The reverse `subClassOf` subjects of every class `nodes` names as a parent, each declared
    by its term listing's provenances or `SCHEMA`."""
    subjects: dict[tuple[str, str], list[ArcSubject]] = {}
    for dcid, arcs in nodes.items():
        provenances = terms[dcid][1] if dcid in terms else (SCHEMA,)
        for parent in arcs.get("subClassOf", ()):
            subjects.setdefault((parent, "subClassOf"), []).append(
                ArcSubject(dcid=dcid, names=(dcid,), provenances=provenances)
            )
    return subjects


def node_targets(
    nodes: Mapping[str, Mapping[str, tuple[str, ...]]],
    terms: Mapping[str, tuple[str, tuple[str, ...]]] = TERMS,
) -> dict[str, dict[str, tuple[ArcTarget, ...]]]:
    """Each node's arcs as `node_all_arc_targets_many` reads them: every `typeOf` target declared by
    the node's `TYPE_PROVENANCES`, its term listing's provenances or `SCHEMA`, in that order,
    and every other value with no provenance. A node holding no value is left out, as the graph
    answers it."""
    targets: dict[str, dict[str, tuple[ArcTarget, ...]]] = {}
    for dcid, arcs in nodes.items():
        if not any(arcs.values()):
            continue
        declared = TYPE_PROVENANCES.get(dcid) or (terms[dcid][1] if dcid in terms else (SCHEMA,))
        targets[dcid] = {
            prop: tuple(
                ArcTarget(value=value, provenances=declared if prop == "typeOf" else ())
                for value in values
            )
            for prop, values in arcs.items()
        }
    return targets


def schema_graph(
    *,
    terms: Mapping[str, tuple[str, tuple[str, ...]]] = TERMS,
    nodes: Mapping[str, Mapping[str, tuple[str, ...]]] = NODES,
    members: Sequence[ArcSubject] = CRS_MEMBERS,
    arc_targets: Mapping[str, Mapping[str, Sequence[ArcTarget]]] = {},
) -> FakeGraphNodeReader:
    """The fake graph over `nodes`, whose node reads `node_targets` answers, with `arc_targets`
    replacing a node's read where it names the node, and whose `<-subClassOf` listings
    `subclass_subjects` answers."""
    return FakeGraphNodeReader(
        nodes=nodes,
        arc_subjects={
            **subclass_subjects(nodes, terms),
            **arc_subjects(terms=terms, members=members),
        },
        arc_targets={**node_targets(nodes, terms), **arc_targets},
    )


_SIMPLE_SUBJECTS = {
    ("Class", "typeOf"): (
        ArcSubject(dcid="FinancialFlow", names=("Financial flow",), provenances=(DFO,)),
        ArcSubject(dcid="Thing", names=("Thing",), provenances=("dc/base/Schema",)),
    ),
    ("Property", "typeOf"): (
        ArcSubject(dcid="crsPurpose", names=("CRS purpose",), provenances=(DFO,)),
    ),
}
_SIMPLE_NODES = {
    "FinancialFlow": {"typeOf": ("Class",), "subClassOf": ("Thing",), "name": ("Financial flow",)},
    "Thing": {"typeOf": ("Class",)},
    "crsPurpose": {"typeOf": ("Property",), "domainIncludes": ("FinancialFlow",)},
    "CRSPurposeCode120": {"typeOf": ("Thing",)},
}
_SIMPLE_TARGETS = node_targets(_SIMPLE_NODES)


class SimpleSchemaReader(FakeGraphNodeReader):
    """A small mixed-origin schema graph, counting the builds in `builds` by their one `Class` listing."""

    def __init__(self) -> None:
        super().__init__(
            nodes=_SIMPLE_NODES, arc_subjects=_SIMPLE_SUBJECTS, arc_targets=_SIMPLE_TARGETS
        )
        self.builds = 0

    def node_arc_subjects(self, dcid, *, property, filters=None, max_results, deadline=None):
        if dcid == "Class":
            self.builds += 1
        return super().node_arc_subjects(
            dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
        )
