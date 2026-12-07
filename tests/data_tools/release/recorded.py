"""The recorded `RawInputs` of `tests/fixtures/graph_release/raw_inputs/raw_inputs.json`, the
platform parts built from them, and the inputs that build the slice's DFO parts.

`SLICE_DECLARATIONS` cuts the declarations to what the twenty-variable slice holds: the CRS
dataset through `crsTypeOfFlow`, the only code enum the slice read, the imputed multilateral
dataset whose variables that enum also reaches, no stated or party words the slice's measured
properties cannot back, and no listed dataset, so the slice's code index loads. The slice reads
no party nodes, so `slice_platform_parts` adds its CRS rows' parties as dev's Spanner holds
them: two by `typeOf` and `name` edges, one country as a placeholder `Node` row an edge names,
and one country not at all. `SLICE_BASE_PARTIES` answers those two countries and the imputed
dataset's donors as the mixer does. `recorded_dfo_arcs` reads the slice's DFO arc table as the
origin catalogue job reads it from Spanner.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Final

import pyarrow as pa

from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.indexes.origin_catalogue.build.arc_reads import (
    DfoArcs,
    dfo_edges_sql,
    read_dfo_arcs,
)
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import ArcTablesBuilder
from dfo_data_tools.platform.publication.jobs import ImportKey
from dfo_data_tools.release.format import conform_part
from dfo_data_tools.release.parts import reads
from dfo_data_tools.release.parts.authored import AUTHORED, literal_id
from dfo_data_tools.release.parts.declarations import DECLARATIONS, Declarations
from dfo_data_tools.release.parts.dfo import read_base_parties
from dfo_data_tools.release.parts.platform import PlatformParts, build_platform_parts
from dfo_data_tools.release.parts.reads import RawInputs
from tests.data_tools.platform.publication.support import FakeBigQuery

FIXTURES = Path(__file__).parents[2] / "fixtures/graph_release"

_NOW = datetime(2026, 10, 19, 6, 0, tzinfo=UTC)
_HISTORY_ROW = {
    "WorkflowExecutionID": "wf-1",
    "Status": "SUCCESS",
    "IngestionFailure": False,
    "CreationTimestamp": _NOW,
    "CompletionTimestamp": _NOW,
}


def _table(recorded: dict, name: str, schema: pa.Schema) -> pa.Table:
    table = recorded["tables"][name]
    columns = list(zip(*table["rows"], strict=True))
    arrays = []
    for field, values in zip(schema, columns, strict=True):
        if pa.types.is_timestamp(field.type):
            values = [None if v is None else datetime.fromisoformat(v) for v in values]
        arrays.append(pa.array(list(values), field.type))
    return pa.Table.from_arrays(arrays, schema=schema)


@cache
def raw_inputs() -> RawInputs:
    recorded = json.loads((FIXTURES / "raw_inputs/raw_inputs.json").read_text())
    return RawInputs(
        import_key=ImportKey.from_rows(None, _HISTORY_ROW, _HISTORY_ROW),
        series_summary=_table(recorded, "series_summary", reads.RAW_SERIES),
        facets=_table(recorded, "facets", reads.RAW_FACETS),
        live_variables=_table(recorded, "live_variables", reads.RAW_LIVE_VARIABLES),
        edges_raw=_table(recorded, "edges_raw", reads.RAW_EDGES),
        nodes_raw=_table(recorded, "nodes_raw", reads.RAW_NODES),
        imports=_table(recorded, "imports", reads.RAW_IMPORTS),
    )


@cache
def platform_parts() -> PlatformParts:
    return build_platform_parts(raw_inputs(), authored=AUTHORED)


_CRS: Final[str] = "provenance/OECDCreditorReportingSystem"
_IMPUTED: Final[str] = "provenance/ONEImputedMultilateralSectors"

SLICE_DECLARATIONS = dataclasses.replace(
    DECLARATIONS,
    code_systems=tuple(
        dataclasses.replace(config, defaults=())
        for config in DECLARATIONS.code_systems
        if config.code_system == "crsTypeOfFlow"
    ),
    datasets=tuple(
        dataclasses.replace(dataset, stated_words=(), party_words=())
        for dataset in DECLARATIONS.datasets
        if dataset.id in (_CRS, _IMPUTED)
    ),
    listed_datasets=(),
    source_code_units={},
    party_kind_overrides={},
    total_groups={},
    private_providers={},
    whole_totals={},
    whole_total_sets=(),
    measure_axes=(),
    measure_partition_labels=(),
    measure_nouns=(),
    shape_slot_defaults=(),
    broad_readings=(),
    partly_stated_values=(),
)

RELEASE_PARTIES: Final[Mapping[str, tuple[str, str]]] = {
    "AsianDevelopmentBank": ("Asian Development Bank", "Organization"),
    "DACAsiaUnallocated": ("Asia, regional", "DACRecipientUnallocatedByCountry"),
}
"""The slice's parties the release holds, by `typeOf` and `name` edges: name and type."""

PLACEHOLDER_PARTY: Final[str] = "country/KGZ"
"""A country DFO's Spanner holds only as a placeholder `Node` row (its dcid as name, typed
`Thing`), there because an edge names it."""

UNHELD_PARTY: Final[str] = "country/TJK"
"""A country with no `Node` row, which therefore no kept edge names."""

MIXER_PARTIES: Final[Mapping[str, dict[str, tuple[str, ...]]]] = {
    "country/KGZ": {
        "typeOf": ("Country",),
        "name": ("Kyrgyzstan",),
        "alternateName": (),
        "dacCode": (),
        "parentEntity": (),
    },
    "country/TJK": {
        "typeOf": ("Country",),
        "name": ("Tajikistan",),
        "alternateName": (),
        "dacCode": (),
        "parentEntity": (),
    },
    **{
        f"country/{iso3}": {
            "typeOf": ("Country",),
            "name": (name,),
            "alternateName": (),
            "dacCode": (),
            "parentEntity": (),
        }
        for iso3, name in (
            ("ARE", "United Arab Emirates"),
            ("CIV", "Côte d'Ivoire"),
            ("CRI", "Costa Rica"),
            ("DNK", "Denmark"),
            ("FRA", "France"),
            ("IRL", "Ireland"),
            ("ISR", "Israel"),
            ("LUX", "Luxembourg"),
            ("PRT", "Portugal"),
            ("SAU", "Saudi Arabia"),
            ("TUN", "Tunisia"),
            ("TUR", "Türkiye"),
        )
    },
}
"""The slice's parties only the mixer answers: the CRS rows' two countries and the imputed
dataset's donors."""


class NoEntityPopulation:
    """A graph double's `node_subjects` that types no node as an entity population, for a
    double that answers `read_base_parties` otherwise."""

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        assert property == "typeOf" and filters is None
        return SubjectPage(dcids=(), truncated=False)


class RecordedMixer(NoEntityPopulation):
    """Answers `node_arcs_many` from `MIXER_PARTIES`, `None` for any other dcid, and each entity
    population with no node."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def node_arcs_many(
        self, dcids: Sequence[str], *, properties: Sequence[str], deadline: float | None = None
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        self.calls.append(tuple(dcids))
        return {
            dcid: None
            if (found := MIXER_PARTIES.get(dcid)) is None
            else {prop: found.get(prop, ()) for prop in properties}
            for dcid in dcids
        }


SLICE_BASE_PARTIES: Final[bytes] = read_base_parties(sorted(MIXER_PARTIES), graph=RecordedMixer())


_PROVENANCE: Final[str] = "provenance/DFOOntology"


@cache
def slice_platform_parts() -> PlatformParts:
    """`platform_parts` with `RELEASE_PARTIES` held by `typeOf` and `name` edges, and
    `PLACEHOLDER_PARTY` as a placeholder `Node` row the first of them names."""
    parts = platform_parts()
    nodes: list[tuple[str, str | None, list[str], str | None]] = []
    edges: list[tuple[str, str, str, str]] = []
    for party, (name, kind) in RELEASE_PARTIES.items():
        nodes += [
            (party, name, [kind], None),
            (kind, kind, ["Class"], None),
            (literal_id(name), "", [], name),
        ]
        edges += [
            (party, "typeOf", kind, _PROVENANCE),
            (party, "name", literal_id(name), _PROVENANCE),
        ]
    nodes.append((PLACEHOLDER_PARTY, PLACEHOLDER_PARTY, ["Thing"], None))
    edges.append((next(iter(RELEASE_PARTIES)), "memberOf", PLACEHOLDER_PARTY, _PROVENANCE))

    node_rows = pa.table(
        {
            "subject_id": [row[0] for row in nodes],
            "name": [row[1] for row in nodes],
            "types": pa.array([row[2] for row in nodes], pa.list_(pa.string())),
            "value": pa.array([row[3] for row in nodes], pa.string()),
            "authored": [False] * len(nodes),
        }
    )
    edge_rows = pa.table(
        {
            column: [row[index] for row in edges]
            for index, column in enumerate(("subject_id", "predicate", "object_id", "provenance"))
        }
    )
    return dataclasses.replace(
        parts,
        nodes=conform_part(
            pa.concat_tables([parts.nodes.cast(node_rows.schema), node_rows]), name="nodes"
        ),
        edges=conform_part(
            pa.concat_tables([parts.edges.cast(edge_rows.schema), edge_rows]), name="edges"
        ),
    )


def recorded_dfo_arcs(into: ArcTablesBuilder) -> DfoArcs:
    """Holds in `into`'s `dfo` table the recorded slice's DFO variables, read by
    `dfo_data_tools.indexes.origin_catalogue.build.arc_reads.read_dfo_arcs` as the catalogue job reads them: `dfo_edges_sql`
    answered from the recorded `Edge` and `Node` rows, the variables with observations from the
    recorded series, and the mixer's answer for each target Spanner holds no row for from the
    authored rows, which were recorded from that answer (`dfo_data_tools.release.parts.authored`)."""
    # Imported here: test modules, which `tests.data_tools.release.support` callers need not load.
    from tests.data_tools.indexes.origin_catalogue.build.test_job import (
        SPANNER_EDGES,
        FakeGraph,
        spanner_rows,
    )

    raw = raw_inputs()
    edges = raw.edges_raw.select(["subject_id", "predicate", "object_id"]).to_pylist()
    declared = {
        edge["subject_id"]
        for edge in edges
        if edge["predicate"] == "typeOf" and edge["object_id"] == "StatisticalVariable"
    }
    rows = spanner_rows(
        [edge for edge in edges if edge["subject_id"] in declared], raw.nodes_raw.to_pylist()
    )
    assert SPANNER_EDGES in dfo_edges_sql("connection")
    mixer = FakeGraph(
        arcs={
            node.subject_id: {"typeOf": node.types, "name": (node.name,)}
            for node in AUTHORED.nodes
            if node.types
        }
    )
    return read_dfo_arcs(
        FakeBigQuery({SPANNER_EDGES: rows}),
        connection="connection",
        observed={
            str(variable) for variable in raw.series_summary["variable_measured"].to_pylist()
        },
        graph=mixer,
        into=into,
    )


IATI: Final[str] = "dataset/InternationalAidTransparencyInitiative"
IATI_MEMBER: Final[str] = "provenance/IATIPublisherProbe"
IATI_VARIABLE: Final[str] = "Amount_IATIProbe"
"""The IATI StatVar `iati_platform_parts` adds: a copy of one of the slice's CRS StatVars that
also binds `iatiTransactionType`, so the CRS spine reaches it through its shared flow code."""
PROVISIONAL_TRANSACTION_TYPE: Final[str] = "dc/provisional/IATITransactionTypeProbe"


def slice_declarations_with_iati() -> Declarations:
    """`SLICE_DECLARATIONS` with IATI declared as `DECLARATIONS` declares it: its dataset, its
    `iatiTransactionType` system and its place in `crsTypeOfFlow`'s listing."""
    (iati,) = [dataset for dataset in DECLARATIONS.datasets if dataset.id == IATI]
    (transaction_type,) = [
        config
        for config in DECLARATIONS.code_systems
        if config.code_system == "iatiTransactionType"
    ]
    (flow,) = SLICE_DECLARATIONS.code_systems
    return dataclasses.replace(
        SLICE_DECLARATIONS,
        code_systems=(
            dataclasses.replace(
                flow, declared_by_every_statvar_of=(*flow.declared_by_every_statvar_of, IATI)
            ),
            transaction_type,
        ),
        datasets=(*SLICE_DECLARATIONS.datasets, iati),
    )


def iati_platform_parts(*, observed: bool) -> PlatformParts:
    """`slice_platform_parts` with an IATI `Dataset` node, its member `IATI_MEMBER` and
    `IATI_VARIABLE`. With `observed`, the variable binds transaction type 3 and the member
    publishes it: every series of the CRS variable it copies, again under the member's facet.
    Without, it binds `PROVISIONAL_TRANSACTION_TYPE`, a `ProvisionalNode`, and no series
    measures it."""
    parts = slice_platform_parts()
    facets = parts.facets.to_pylist()
    (crs_facet,) = [row for row in facets if row["provenance"] == _CRS]
    series = parts.series.to_pylist()
    copied = sorted(
        {row["variable_measured"] for row in series if row["facet_id"] == crs_facet["facet_id"]}
    )[0]
    code = "IATITransactionType3" if observed else PROVISIONAL_TRANSACTION_TYPE
    edges = [
        {**row, "subject_id": IATI_VARIABLE, "provenance": IATI_MEMBER}
        for row in parts.edges.to_pylist()
        if row["subject_id"] == copied
    ]
    edges += [
        {
            "subject_id": IATI_VARIABLE,
            "predicate": "constraintProperties",
            "object_id": "iatiTransactionType",
            "provenance": IATI_MEMBER,
        },
        {
            "subject_id": IATI_VARIABLE,
            "predicate": "iatiTransactionType",
            "object_id": code,
            "provenance": IATI_MEMBER,
        },
        {
            "subject_id": IATI_MEMBER,
            "predicate": "isPartOf",
            "object_id": IATI,
            "provenance": _PROVENANCE,
        },
    ]
    nodes = [
        {**row, "subject_id": IATI_VARIABLE}
        for row in parts.nodes.to_pylist()
        if row["subject_id"] == copied
    ]
    nodes += [
        {
            "subject_id": IATI,
            "name": "IATI",
            "types": ["Dataset"],
            "value": None,
            "authored": False,
        },
        {
            "subject_id": "iatiTransactionType",
            "name": "IATI transaction type",
            "types": ["Property"],
            "value": "iatiTransactionType",
            "authored": False,
        },
        {
            "subject_id": IATI_MEMBER,
            "name": "IATI publisher",
            "types": ["Provenance"],
            "value": None,
            "authored": False,
        },
        {
            "subject_id": code,
            "name": code,
            "types": ["IATITransactionTypeEnum" if observed else "ProvisionalNode"],
            "value": None,
            "authored": False,
        },
    ]
    if observed:
        facets.append({**crs_facet, "facet_id": "iati-probe", "provenance": IATI_MEMBER})
        series += [
            {**row, "variable_measured": IATI_VARIABLE, "facet_id": "iati-probe"}
            for row in series
            if row["variable_measured"] == copied and row["facet_id"] == crs_facet["facet_id"]
        ]
    return dataclasses.replace(
        parts,
        facets=conform_part(pa.Table.from_pylist(facets), name="facets"),
        series=conform_part(pa.Table.from_pylist(series), name="series"),
        nodes=conform_part(
            pa.concat_tables(
                [parts.nodes.cast(_PLAIN_NODES), pa.Table.from_pylist(nodes, _PLAIN_NODES)]
            ),
            name="nodes",
        ),
        edges=conform_part(
            pa.concat_tables(
                [parts.edges.cast(_PLAIN_EDGES), pa.Table.from_pylist(edges, _PLAIN_EDGES)]
            ),
            name="edges",
        ),
    )


_PLAIN_NODES: Final = pa.schema(
    {
        "subject_id": pa.string(),
        "name": pa.string(),
        "types": pa.list_(pa.string()),
        "value": pa.string(),
        "authored": pa.bool_(),
    }
)
_PLAIN_EDGES: Final = pa.schema(
    {column: pa.string() for column in ("subject_id", "predicate", "object_id", "provenance")}
)
