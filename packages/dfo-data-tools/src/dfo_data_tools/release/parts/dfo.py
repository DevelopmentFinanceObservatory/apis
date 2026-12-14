"""The DFO layer, built from the platform parts, `Declarations` and the base parties.

`dfo_inputs` reads a release's coverage view and a `ReleaseGraphReader` once, for both
`base_party_ids` and `build_dfo_parts`. `build_dfo_parts` returns each DFO part's bytes. `declarations` is `declarations_json`.
`code_index_blocks` is the code index document, built by `dfo_data_tools.indexes.code_index.exchange.export.export_index` over
`ReleaseGraphReader`, a reader over the `edges` and `nodes` parts. It takes each variable's
datasets, and so the listed datasets' variables, from every row of `series`, whatever roles
the variable declares, and the parties from `coverage_rows` over `series`, so the code index and
coverage read one release. The document's stamp has only what its
blocks determine, so an unchanged index keeps its bytes and its part across releases. `dfo_data_tools.release.serving.views` stamps
the release id and read time from the manifest when it opens the index.

The parties block needs each provider's and recipient's type, name and OECD provider codes
(`dacCode`). DFO's Spanner has the type and name for organisations but not for the countries
of the base Data Commons graph, which it represents as placeholder `Node` rows (types `Thing` or
`Country`, the dcid as name) or not at all. A party is present in the release only when `edges` includes
its `typeOf` and `name` arcs, and its provider codes are then the `dacCode` edges it has, if any.
The builder reads every other party (`base_party_ids`) from the mixer once, with its `typeOf`,
`name`, `dacCode` and `parentEntity` arcs and every `parentEntity` ancestor's
(`read_base_parties`), and stores the answer as the `base_parties` part. `export_parties` reads
the release first and `base_parties` for the rest, so a base party's parent reaches the code
index (`PartyRow.parent`). Every other block reads the release alone. The base-party read also
reads the graph's whole entity populations (`dfo_data_tools.indexes.entity_resolution.pack.entities.ENTITY_TYPES`, by
`<-typeOf`) and takes every node's `alternateName`, which `entities` reads.
The export also checks each national-currency indicator-code pin against the place each facet is
at (`DfoInputs.place_units`) and the currency the graph's `nationalCurrencyOf` arcs name for
that place. The builder reads those arcs once (`read_national_currency_blob`) and stores
them as the `national_currencies` part.

`entities` lists the organisations and DAC aggregates the `dfo_graph` resolver pack names
(`dfo_data_tools.indexes.entity_resolution.pack.entities`), from the code index's parties and their arcs, read as
`export_parties` reads them.
Every part serialises deterministically, so a rebuild from the stored parts gives the same
bytes with no mixer call.

Declarations that withhold datasets (`Declarations.withheld`) build from the platform parts less
the withheld datasets' members' facets and indicator and less every `StatVar` binding a removed code
system's property, observed or not, with its edges and node row (`_without_withheld`), before
any read. So no read of the DFO layer sees a withheld dataset, whatever the graph has.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Protocol, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.datacommons.graph.visible_arcs import mixer_target, visible_mask
from dfo_data_tools.indexes.code_index.exchange.export import (
    CoverageJoin,
    DatasetMembers,
    check_member_series,
    export_index,
    index_bytes,
    resolve_dataset_members,
)
from dfo_data_tools.indexes.code_index.exchange.export_codes import (
    ExportRefused,
    PartyPublication,
)
from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.entity_resolution.pack.entities import (
    ENTITY_TYPES,
    EntityRefused,
    entities_json,
    entity_records,
)
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    DONOR_COLUMN,
    FACET_COLUMN,
    FIRST_YEAR_COLUMN,
    LAST_YEAR_COLUMN,
    RECIPIENT_COLUMN,
    widen_span,
)
from dfo_data_tools.materialise.facets.national_currency import (
    NationalCurrencyReader,
    read_national_currency_codes,
)
from dfo_data_tools.release.format import StagedPart, write_blob_part
from dfo_data_tools.release.parts.coverage import coverage_rows, role_map
from dfo_data_tools.release.parts.declarations import Declarations, Withheld
from dfo_data_tools.release.parts.platform import PlatformParts, PlatformRefusal

if TYPE_CHECKING:
    from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
    from dfo_data_tools.platform.vocabulary.roles import RoleAxis

GRAPH_ENDPOINT: Final[str] = "graph_release"
"""The code index stamp's `graph_endpoint`: the release's own `edges` and `nodes` parts."""

_TYPE_OF: Final[str] = "typeOf"
_NAME: Final[str] = "name"
_DAC_CODE: Final[str] = "dacCode"
_PARENT_ENTITY: Final[str] = "parentEntity"
_PARTY_PROPERTIES: Final[tuple[str, ...]] = (_NAME, _TYPE_OF)
"""The arcs that make a party release-held (`_release_held`)."""
_BASE_PARTY_PROPERTIES: Final[tuple[str, ...]] = (
    "alternateName",
    _DAC_CODE,
    _NAME,
    _PARENT_ENTITY,
    _TYPE_OF,
)
"""The arcs `read_base_parties` reads for a party the release does not hold, for each node of
the entity populations and for each of their `parentEntity` ancestors."""
_PARTY_AXES: Final[Mapping[str, RoleAxis]] = {
    DONOR_COLUMN: "origin",
    RECIPIENT_COLUMN: "destination",
}
_SERIES_ENTITY_COLUMNS: Final[tuple[str, ...]] = (
    "entity1",
    "entity2",
    "entity3",
    "extra_entities_id",
)
"""The platform `series` columns that, with the variable, name a series inside one facet."""
_SOURCES: Final[Mapping[str, str]] = {
    "declarations": "graph_release.dfo.declarations",
    "code_index_blocks": "graph_release.dfo.code_index_blocks",
    "base_parties": "mixer.node",
    "entities": "graph_release.dfo.entities",
    "national_currencies": "mixer.node",
}

WITHHELD_SYSTEM_COVERED: Final[str] = "withheld_system_covered"
"""`PlatformRefusal.detail_code` for a series of a dataset the build keeps that measures a StatVar
binding a code system withholding removed (`_without_withheld`). Only the withheld datasets
state such a system, so the series contradicts the declarations. The rows are each StatVar,
the removed property it binds and the provenance publishing it, sorted."""

NO_NATIONAL_CURRENCIES: Final[bytes] = b"{}\n"
"""A `national_currencies` part naming no place's currency. A national-currency series-code pin
cannot build over it."""


class Page(Protocol):
    """A page of subjects, as `dfo_data_tools.datacommons.graph.wire.records.SubjectPage` and `dfo_data_tools.indexes.statvar_members.types.SubjectPage` give it."""

    @property
    def dcids(self) -> tuple[str, ...]: ...

    @property
    def truncated(self) -> bool: ...


class ArcReader(Protocol):
    """The reads `read_base_parties` makes. `dfo_data_tools.datacommons.graph.client.GraphClient` implements them."""

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
    ) -> Page: ...

    def node_arcs_many(
        self, dcids: Sequence[str], *, properties: Sequence[str]
    ) -> dict[str, dict[str, tuple[str, ...]] | None]: ...


@dataclass(frozen=True)
class DfoParts:
    """The bytes of each DFO part."""

    declarations: bytes
    code_index_blocks: bytes
    base_parties: bytes
    entities: bytes
    national_currencies: bytes

    def blobs(self) -> Mapping[str, bytes]:
        """Each part's bytes by part name, as `dfo_data_tools.release.format.JSON_PARTS` names them."""
        return {
            "declarations": self.declarations,
            "code_index_blocks": self.code_index_blocks,
            "base_parties": self.base_parties,
            "entities": self.entities,
            "national_currencies": self.national_currencies,
        }


@dataclass(frozen=True)
class DfoInputs:
    """What the DFO layer reads of one release: `declarations`, the coverage view `coverage`
    (`coverage_rows` over `series`), each facet's provenance, each variable's sorted
    provenances and facet units from every indicator of it, the places of its indicator
    (`PlaceUnits`), a `ReleaseGraphReader` over `edges` and `nodes`, and each declared
    dataset's member provenances (`datasets`, `dfo_data_tools.indexes.code_index.exchange.export.resolve_dataset_members`)."""

    declarations: Declarations
    coverage: pa.Table
    facet_provenances: Mapping[str, str]
    provenances: Mapping[str, tuple[str, ...]]
    units: Mapping[str, Mapping[str, frozenset[str | None]]]
    place_units: PlaceUnits
    reader: ReleaseGraphReader
    datasets: DatasetMembers

    def facet_dataset(self, facet_id: str) -> str:
        """The dataset of the provenance facet `facet_id` includes."""
        provenance = self.facet_provenances[facet_id]
        return self.datasets.dataset_of.get(provenance, provenance)


def dfo_inputs(platform: PlatformParts, declarations: Declarations) -> DfoInputs:
    """The `DfoInputs` of `platform` under `declarations`, over `platform` less what
    `declarations.withheld` withholds (`_without_withheld`).

    Raises `ValueError` for declarations with no role axes, code systems or datasets, and
    `PlatformRefusal` where `role_map` or `coverage_rows` refuses, with code `dangling_edge`
    where an edge names a node the `nodes` part lacks, or with code `code_index_export_refused`
    where the declared datasets' members do not resolve (`resolve_dataset_members`) or two
    members of one dataset have the same indicator (`check_member_series`), with the
    export's code, rows and count of rows left out, or with detail code
    `WITHHELD_SYSTEM_COVERED` where a kept dataset measures a `StatVar` of a removed system.
    """
    empty = [
        name
        for name in ("role_axes", "code_systems", "datasets")
        if not getattr(declarations, name)
    ]
    if empty:
        raise ValueError(f"declarations hold no {', '.join(empty)}; the DFO layer needs them")
    if declarations.withheld is not None:
        platform = _without_withheld(platform, declarations.withheld)
    coverage = coverage_rows(platform.series, role_map(platform.edges, declarations.role_axes))
    facet_provenances = _facet_provenances(platform.facets)
    provenances, units, place_units = variable_facets(
        platform.series, platform.facets, facet_provenances
    )
    reader = ReleaseGraphReader(edges=platform.edges, nodes=platform.nodes)
    try:
        datasets = resolve_dataset_members(
            reader,
            declared=[dataset.id for dataset in declarations.datasets],
            listed=declarations.listed_datasets,
            covered=set(facet_provenances.values()),
        )
        witnesses, conflicts = member_series(platform.series, facet_provenances, datasets)
        check_member_series(witnesses, datasets.dataset_of, conflicts=conflicts)
    except ExportRefused as exc:
        raise PlatformRefusal(
            "code_index_export_refused",
            str(exc),
            detail_code=exc.code,
            rows=exc.rows,
            omitted=exc.omitted,
        ) from exc
    return DfoInputs(
        declarations=declarations,
        coverage=coverage,
        facet_provenances=facet_provenances,
        provenances=provenances,
        units=units,
        place_units=place_units,
        reader=reader,
        datasets=datasets,
    )


def _without_withheld(platform: PlatformParts, withheld: Withheld) -> PlatformParts:
    """`platform` less the facets of the `withheld` datasets' members and their indicator, and
    less every `StatVar` with an edge whose predicate is a code system `withheld` removed: its
    edges, the edges naming it and its node row. A withheld dataset's members are read as the
    build reads a declared dataset's (`resolve_dataset_members`), where a withheld `Dataset`
    the graph does not have yet has none. Raises `PlatformRefusal` with detail code
    `WITHHELD_SYSTEM_COVERED` where a kept indicator measures such a `StatVar`."""
    facet_provenances = _facet_provenances(platform.facets)
    ids = [dataset.id for dataset in withheld.datasets]
    try:
        members = resolve_dataset_members(
            ReleaseGraphReader(edges=platform.edges, nodes=platform.nodes),
            declared=ids,
            listed=(),
            covered=set(facet_provenances.values()),
            may_be_empty=True,
        )
    except ExportRefused as exc:
        raise PlatformRefusal(
            "code_index_export_refused",
            str(exc),
            detail_code=exc.code,
            rows=exc.rows,
            omitted=exc.omitted,
        ) from exc
    provenances = {provenance for dataset in ids for provenance in members.members[dataset]}
    withheld_facets = sorted(
        facet for facet, provenance in facet_provenances.items() if provenance in provenances
    )
    withheld_facet_ids = pa.array(withheld_facets, pa.string())
    facets = platform.facets.filter(
        pc.invert(pc.is_in(platform.facets["facet_id"], value_set=withheld_facet_ids))
    )
    series = platform.series.filter(
        pc.invert(pc.is_in(platform.series["facet_id"], value_set=withheld_facet_ids))
    )

    edges = platform.edges
    binding = edges.filter(
        pc.is_in(edges["predicate"], value_set=pa.array(withheld.code_systems, pa.string()))
    )
    removed = pa.array(
        sorted(set(cast("list[str]", _strings(binding["subject_id"]).to_pylist()))), pa.string()
    )
    covered = series.filter(pc.is_in(series["variable_measured"], value_set=removed))
    if covered.num_rows:
        property_of = dict(
            zip(
                cast("list[str]", _strings(binding["subject_id"]).to_pylist()),
                cast("list[str]", _strings(binding["predicate"]).to_pylist()),
                strict=True,
            )
        )
        rows = tuple(
            sorted(
                {
                    (variable, property_of[variable], facet_provenances[facet])
                    for variable, facet in zip(
                        cast("list[str]", _strings(covered["variable_measured"]).to_pylist()),
                        cast("list[str]", _strings(covered["facet_id"]).to_pylist()),
                        strict=True,
                    )
                }
            )
        )
        raise PlatformRefusal(
            "code_index_export_refused",
            f"kept datasets measure StatVars binding code systems withholding removed: "
            f"{list(rows[:5])} (StatVar, property, provenance); only a withheld dataset states "
            "such a system",
            detail_code=WITHHELD_SYSTEM_COVERED,
            rows=rows,
        )
    edges = edges.filter(pc.invert(pc.is_in(edges["subject_id"], value_set=removed)))
    edges = edges.filter(pc.invert(pc.is_in(edges["object_id"], value_set=removed)))
    nodes = platform.nodes.filter(
        pc.invert(pc.is_in(platform.nodes["subject_id"], value_set=removed))
    )
    return dataclasses.replace(platform, facets=facets, series=series, edges=edges, nodes=nodes)


def base_party_ids(inputs: DfoInputs) -> tuple[str, ...]:
    """The parties of the declared and listed datasets absent from the release, sorted. These
    are the ids `read_base_parties` reads."""
    parties = dataset_parties(inputs, _party_datasets(inputs.declarations))
    return tuple(party for party in sorted(parties) if not _release_held(inputs.reader, party))


class MissingBaseParties(LookupError):
    """The mixer answered no node for some base parties. Every base party is a node of the base
    graph, so an empty answer is a fault of the mixer."""


ENTITY_POPULATION_CEILING: Final[int] = 5000
"""The most nodes `read_base_parties` reads of one entity population (`ENTITY_TYPES`)."""


class EntityPopulationOverCeiling(PlatformRefusal):
    """An entity population (`ENTITY_TYPES`) has more than `ENTITY_POPULATION_CEILING` nodes.
    The graph's state refuses the release, whatever the code under build: a cut population would
    leave out an arbitrary share of the organisations, so the release is refused with code
    `entities_refused`, and `dfo_data_tools.release.jobs.rebuild` exits as for a graph that cannot answer."""

    def __init__(self, graph_type: str) -> None:
        super().__init__(
            "entities_refused",
            f"the {graph_type} population has more than {ENTITY_POPULATION_CEILING} nodes",
        )


def read_base_parties(party_ids: Sequence[str], *, graph: ArcReader) -> bytes:
    """The `alternateName`, `dacCode`, `name`, `parentEntity` and `typeOf` of each party and of
    each node of the graph's entity populations (`ENTITY_TYPES`, read by `<-typeOf`) as `graph`
    answers them, and the same arcs of every node on their `parentEntity` chains, as JSON with
    sorted keys and sorted values. The ancestors let `export_parties` walk a chain through a node
    no dataset publishes up to a party that one does. Raises `MissingBaseParties` when `graph`
    has no node for a party or population node, and `EntityPopulationOverCeiling` when a
    population has more than `ENTITY_POPULATION_CEILING` nodes. An
    ancestor `graph` has no node for is left out, ending its chain. A read error propagates."""
    population: set[str] = set()
    for graph_type in ENTITY_TYPES:
        page = graph.node_subjects(
            graph_type, property=_TYPE_OF, max_results=ENTITY_POPULATION_CEILING
        )
        if page.truncated:
            raise EntityPopulationOverCeiling(graph_type)
        population.update(page.dcids)
    ids = sorted(set(party_ids) | population)
    found = graph.node_arcs_many(ids, properties=list(_BASE_PARTY_PROPERTIES))
    answered = {party: arcs for party in ids if (arcs := found.get(party)) is not None}
    if missing := [party for party in ids if party not in answered]:
        raise MissingBaseParties(
            f"the mixer holds no node for {len(missing)} base party(ies): {missing[:5]}"
        )
    read = set(ids)
    frontier = _parents_outside(answered.values(), read)
    while frontier:
        read.update(frontier)
        found = graph.node_arcs_many(frontier, properties=list(_BASE_PARTY_PROPERTIES))
        ancestors = {node: arcs for node in frontier if (arcs := found.get(node)) is not None}
        answered.update(ancestors)
        frontier = _parents_outside(ancestors.values(), read)
    document = {
        party: {prop: sorted(set(arcs.get(prop, ()))) for prop in _BASE_PARTY_PROPERTIES}
        for party, arcs in answered.items()
    }
    return (json.dumps(document, sort_keys=True, ensure_ascii=False, indent=1) + "\n").encode(
        "utf-8"
    )


def _parents_outside(arcs: Iterable[Mapping[str, Sequence[str]]], read: set[str]) -> list[str]:
    """The `parentEntity` targets of `arcs` not in `read`, sorted."""
    return sorted({parent for node in arcs for parent in node.get(_PARENT_ENTITY, ())} - read)


def read_national_currency_blob(graph: NationalCurrencyReader) -> bytes:
    """Each place's national currencies as `graph` names them through `nationalCurrencyOf`
    (`dfo_data_tools.materialise.facets.national_currency.read_national_currency_codes`), as JSON with sorted keys
    and sorted ISO codes. A read error propagates."""
    named = read_national_currency_codes(graph, deadline=None)
    document = {place: sorted(codes) for place, codes in named.items()}
    return (json.dumps(document, sort_keys=True, indent=1) + "\n").encode("utf-8")


def build_dfo_parts(
    inputs: DfoInputs,
    base_parties: bytes,
    national_currencies: bytes = NO_NATIONAL_CURRENCIES,
) -> DfoParts:
    """The DFO parts of `inputs`, with `base_parties` (`read_base_parties`) answering the parties
    the release does not and `national_currencies` (`read_national_currency_blob`) the currency each
    place owns.

    Raises `PlatformRefusal` with code `code_index_export_refused` where the code-index export
    refuses the graph, as for a party neither the release nor `base_parties` answers, including
    the export's code and rows where it gives them (`ExportRefused.code`, `.rows`), with
    code `code_index_unloadable` where the exported document does not load, and with code
    `entities_refused` where an entity record does not build (`entity_records`).
    """
    base = json.loads(base_parties)
    party_reader = _PartyReader(inputs.reader, base=base)
    try:
        document = _code_index_document(inputs, party_reader, json.loads(national_currencies))
    except ExportRefused as exc:
        raise PlatformRefusal(
            "code_index_export_refused",
            str(exc),
            detail_code=exc.code,
            rows=exc.rows,
            omitted=exc.omitted,
        ) from exc
    try:
        declarations = inputs.declarations
        index = parse_index(
            document,
            source="code_index_blocks",
            quantities=declarations.quantities,
            concepts=declarations.concepts,
            code_systems=declarations.code_systems,
        )
    except ValueError as exc:
        raise PlatformRefusal("code_index_unloadable", str(exc)) from exc
    try:
        entities = entity_records(
            index,
            party_reader,
            population=[
                dcid
                for dcid, arcs in base.items()
                if arcs is not None and set(arcs.get(_TYPE_OF, ())) & set(ENTITY_TYPES)
            ],
        )
    except EntityRefused as exc:
        raise PlatformRefusal("entities_refused", str(exc)) from exc
    return DfoParts(
        declarations=inputs.declarations.declarations_json(),
        code_index_blocks=index_bytes(document),
        base_parties=base_parties,
        entities=entities_json(entities),
        national_currencies=national_currencies,
    )


def _code_index_document(
    inputs: DfoInputs,
    party_reader: _PartyReader,
    national_currencies: Mapping[str, Sequence[str]],
) -> dict:
    """The code index document (`dfo_data_tools.indexes.code_index.exchange.export.export_index`) over the release, each
    variable's datasets from every indicator (`_variable_datasets`), parties from the coverage
    view, party types and names from `party_reader`, and `GRAPH_ENDPOINT` as its source."""
    declarations = inputs.declarations
    return export_index(
        inputs.reader,
        graph_endpoint=GRAPH_ENDPOINT,
        coverage=CoverageJoin(
            provenances=_variable_datasets(inputs),
            units=inputs.units,
            place_units=inputs.place_units,
            national_currencies=national_currencies,
            parties=dataset_parties(inputs, _party_datasets(declarations)),
            members=inputs.datasets.members,
        ),
        party_reader=party_reader,
        code_systems=declarations.code_systems,
        measure_axes=declarations.measure_axes,
        measure_partition_labels=declarations.measure_partition_labels,
        measure_nouns=declarations.measure_nouns,
        datasets=declarations.datasets,
        party_type_kinds=declarations.party_type_kinds,
        shape_slot_defaults=declarations.shape_slot_defaults,
        broad_readings=declarations.broad_readings,
        partly_stated_values=declarations.partly_stated_values,
        implied_values=declarations.implied_values,
        measure_classes=declarations.measure_classes,
        variable_aliases=declarations.variable_aliases,
        stat_type_words=declarations.stat_type_words,
        party_kind_overrides=declarations.party_kind_overrides,
        total_groups=declarations.total_groups,
        private_providers=declarations.private_providers,
        whole_totals=declarations.whole_totals,
        whole_total_sets=declarations.whole_total_sets,
        listed_datasets=declarations.listed_datasets,
        source_code_units=declarations.source_code_units,
        quantities=declarations.quantities,
        concepts=declarations.concepts,
    )


def stage_dfo_parts(parts: DfoParts, *, staging_dir: Path, execution_id: str) -> list[StagedPart]:
    """Writes every DFO part to `staging_dir`."""
    return [
        write_blob_part(
            data,
            staging_dir=staging_dir,
            name=name,
            source=_SOURCES[name],
            produced_by_execution=execution_id,
        )
        for name, data in parts.blobs().items()
    ]


def _party_datasets(declarations: Declarations) -> set[str]:
    return {dataset.id for dataset in declarations.datasets} | set(declarations.listed_datasets)


def _release_held(reader: ReleaseGraphReader, party: str) -> bool:
    """Whether `edges` includes the `typeOf` and `name` arcs of `party`. A placeholder `Node`
    row's types and name are not the party's. The mixer answers those parties from the base
    graph. A party in the release does not need any `dacCode` edge: `export_parties` reads one where the
    release has it and no provider code where it has none."""
    return all(reader.asserts(party, prop) for prop in _PARTY_PROPERTIES)


def _facet_provenances(facets: pa.Table) -> dict[str, str]:
    return dict(
        zip(
            cast("list[str]", _strings(facets["facet_id"]).to_pylist()),
            cast("list[str]", _strings(facets["provenance"]).to_pylist()),
            strict=True,
        )
    )


MEMBER_SERIES_WITNESSES: Final[int] = 100
"""The shared series keys `_member_series` reads back as witnesses. At least the gate's
`_EXAMPLES`, so a finding shows as many rows as it holds."""


def member_series(
    series: pa.Table, facet_provenances: Mapping[str, str], datasets: DatasetMembers
) -> tuple[list[tuple[tuple[str, ...], str]], int]:
    """The indicator keys of the platform `series` (variable, entities and extra-entities id) that
    two member provenances of one dataset have: some as witnesses, and their count.

    The count is the number of `(dataset, series key)` pairs two members have. The witnesses are
    each indicator key of the first `MEMBER_SERIES_WITNESSES` of those pairs by dictionary code,
    which is key order in a conformed part, with each member provenance whose facets have it.
    Only the facets of datasets of several members are read. The platform indicator includes
    place-keyed indicator that the role coverage view leaves out. The count of distinct member
    provenances per dataset and indicator key runs in Arrow over dictionary codes, and only the
    witnesses' keys become strings, so a release decodes at most `MEMBER_SERIES_WITNESSES`
    keys whether its members partition their indicator or share all of them."""
    provenances = sorted(
        {
            provenance
            for members in datasets.members.values()
            if len(members) > 1
            for provenance in members
        }
    )
    facet = _dictionary(series["facet_id"])
    code_of = {provenance: code for code, provenance in enumerate(provenances)}
    entry_provenance = np.array(
        [
            code_of.get(facet_provenances.get(entry, ""), -1)
            for entry in cast("list[str]", facet.dictionary.to_pylist())
        ],
        np.int32,
    )
    if not (entry_provenance >= 0).any():
        return [], 0
    dataset_ids = sorted({datasets.dataset_of.get(p, p) for p in provenances})
    provenance_dataset = np.array(
        [dataset_ids.index(datasets.dataset_of.get(p, p)) for p in provenances], np.int32
    )
    if facet.indices.null_count:
        facet_codes = facet.indices.fill_null(-1).to_numpy()
        slot = np.where(facet_codes < 0, -1, entry_provenance[facet_codes])
    else:
        slot = entry_provenance[facet.indices.to_numpy()]
    held = np.flatnonzero(slot >= 0)
    key = [
        "variable_measured",
        *(name for name in _SERIES_ENTITY_COLUMNS if name in series.column_names),
    ]
    dictionaries = {name: _dictionary(series[name]) for name in key}
    columns = {name: _entity_codes(array).take(held) for name, array in dictionaries.items()}
    columns["provenance"] = pa.array(slot[held])
    columns["dataset"] = pa.array(provenance_dataset[slot[held]])
    rows = pa.table(columns)
    group = [*key, "dataset"]
    distinct_provenances: tuple[str, Literal["count_distinct"]] = (
        "provenance",
        "count_distinct",
    )
    counts = rows.group_by(group, use_threads=False).aggregate((distinct_provenances,))
    conflicts = counts.filter(pc.field("provenance_count_distinct") > 1).select(group)
    if not conflicts.num_rows:
        return [], 0
    order: list[tuple[str, Literal["ascending", "descending"]]] = [
        (name, "ascending") for name in group
    ]
    first = conflicts.sort_by(order).slice(0, MEMBER_SERIES_WITNESSES)
    found = rows.join(first, keys=group, join_type="left semi", use_threads=False)
    pairs = found.group_by([*key, "provenance"], use_threads=False).aggregate([])
    values = [_decoded(pairs[name], dictionaries[name].dictionary) for name in key]
    values.append(
        [provenances[code] for code in cast("list[int]", pairs["provenance"].to_pylist())]
    )
    witnesses = [(tuple(row[:-1]), row[-1]) for row in zip(*values, strict=True)]
    return witnesses, conflicts.num_rows


def _dictionary(column: pa.ChunkedArray) -> pa.DictionaryArray:
    """`column` as one dictionary array, its chunks on one dictionary, whose dictionary contains
    each value once and no null, and whose indices are signed. A column that arrives otherwise
    is decoded and encoded again, so a code identifies one string for any indicator table. A conformed
    part already has this form and is not decoded."""
    if not pa.types.is_dictionary(column.type):
        column = pc.dictionary_encode(column)
    array = cast("pa.DictionaryArray", column.unify_dictionaries().combine_chunks())
    dictionary = array.dictionary
    if dictionary.null_count or len(pc.unique(dictionary)) < len(dictionary):
        array = cast("pa.DictionaryArray", pc.dictionary_encode(array.cast(dictionary.type)))
    if pa.types.is_unsigned_integer(array.type.index_type):
        array = pa.DictionaryArray.from_arrays(array.indices.cast(pa.int64()), array.dictionary)
    return array


def _entity_codes(array: pa.DictionaryArray) -> pa.Array:
    """The dictionary codes of `array`, a null taking the code of `ABSENT_ENTITY`, or -1 where
    the dictionary lacks it, so a null and an absent entity name one key."""
    absent = pc.index(array.dictionary, ABSENT_ENTITY).as_py()
    return array.indices.fill_null(pa.scalar(absent, array.indices.type))


def _decoded(codes: pa.ChunkedArray, dictionary: pa.Array) -> list[str]:
    """`codes` (`_entity_codes`) as strings of `dictionary`, -1 as `ABSENT_ENTITY`."""
    entries = pa.concat_arrays([dictionary, pa.array([ABSENT_ENTITY], dictionary.type)])
    at = codes.to_numpy()
    return cast("list[str]", entries.take(np.where(at < 0, len(dictionary), at)).to_pylist())


def _variable_datasets(inputs: DfoInputs) -> dict[str, tuple[str, ...]]:
    """Each variable's sorted datasets, from the provenances of every indicator of it
    (`DfoInputs.provenances`), each provenance read as its dataset (`DatasetMembers.dataset_of`)."""
    dataset_of = inputs.datasets.dataset_of
    return {
        variable: tuple(sorted({dataset_of.get(provenance, provenance) for provenance in held}))
        for variable, held in inputs.provenances.items()
    }


def variable_facets(
    series: pa.Table, facets: pa.Table, facet_provenances: Mapping[str, str]
) -> tuple[
    dict[str, tuple[str, ...]],
    dict[str, dict[str, frozenset[str | None]]],
    PlaceUnits,
]:
    """Each variable of `series` with its sorted provenances, with the units of its facets
    under each provenance (a facet with no unit gives `None`), from its indicator's facets
    (`facets`, whose provenances `facet_provenances` maps by facet), grouping `series` once,
    and the `(place, unit)` pairs of each variable's indicator (`PlaceUnits`), grouped for a
    variable when it is first asked for.

    Every indicator counts, whatever roles its variable declares. A variable whose
    `observationProperties` name no provider or recipient (one observed `observationAbout` a
    place alone) has no coverage row, and its facets' datasets publish it. Raises
    `PlatformRefusal` with code `unknown_facet` for an indicator naming a facet
    `facet_provenances` lacks.
    """
    pairs = (
        series.select(["variable_measured", "facet_id"])
        .unify_dictionaries()
        .group_by(["variable_measured", "facet_id"], use_threads=False)
        .aggregate([])
    )
    variables = cast("list[str]", _strings(pairs["variable_measured"]).to_pylist())
    facet_ids = cast("list[str]", _strings(pairs["facet_id"]).to_pylist())
    if unknown := sorted(set(facet_ids) - facet_provenances.keys()):
        raise PlatformRefusal(
            "unknown_facet", f"series name facets the facet read lacks: {unknown[:5]}"
        )
    unit_of = dict(
        zip(
            cast("list[str]", _strings(facets["facet_id"]).to_pylist()),
            facets["unit"].to_pylist(),
            strict=True,
        )
    )
    found: dict[str, dict[str, set[str | None]]] = {}
    for variable, facet_id in zip(variables, facet_ids, strict=True):
        found.setdefault(variable, {}).setdefault(facet_provenances[facet_id], set()).add(
            unit_of.get(facet_id)
        )
    provenances = {variable: tuple(sorted(units)) for variable, units in found.items()}
    units = {
        variable: {provenance: frozenset(held) for provenance, held in by_provenance.items()}
        for variable, by_provenance in found.items()
    }
    return provenances, units, PlaceUnits(series, unit_of, facet_provenances, variables=found)


class PlaceUnits(Mapping[str, Mapping[str, frozenset[tuple[str, str | None]]]]):
    """The `(place, unit)` pair of each indicator of a variable (`entity1` and its facet's unit)
    under each provenance, by variable. Only a national-currency indicator-code pin reads it
    (`dfo_data_tools.indexes.code_index.exchange.export_statvars._check_national_currency_pins`), for its code's few statistical variables, so a
    variable's indicators are grouped by place when it is first asked for (`grouped`), and the
    release's millions of indicators are never grouped by place whole."""

    def __init__(
        self,
        series: pa.Table,
        unit_of: Mapping[str, str | None],
        facet_provenances: Mapping[str, str],
        *,
        variables: Collection[str],
    ) -> None:
        self._series = series
        self._unit_of = unit_of
        self._facet_provenances = facet_provenances
        self._variables = tuple(variables)
        self._grouped: dict[str, dict[str, frozenset[tuple[str, str | None]]]] = {}

    @property
    def grouped(self) -> frozenset[str]:
        """The variables whose indicators have been grouped by place so far."""
        return frozenset(self._grouped)

    def __getitem__(self, variable: str) -> Mapping[str, frozenset[tuple[str, str | None]]]:
        if variable not in self._variables:
            raise KeyError(variable)
        if (held := self._grouped.get(variable)) is not None:
            return held
        rows = (
            self._series.select(["entity1", "facet_id"])
            .filter(pc.equal(_strings(self._series["variable_measured"]), pa.scalar(variable)))
            .unify_dictionaries()
        )
        pairs = rows.group_by(["entity1", "facet_id"], use_threads=False).aggregate([])
        at_places: dict[str, set[tuple[str, str | None]]] = {}
        for place, facet_id in zip(
            cast("list[str]", _strings(pairs["entity1"]).to_pylist()),
            cast("list[str]", _strings(pairs["facet_id"]).to_pylist()),
            strict=True,
        ):
            at_places.setdefault(self._facet_provenances[facet_id], set()).add(
                (place, self._unit_of.get(facet_id))
            )
        held = self._grouped[variable] = {
            provenance: frozenset(pairs) for provenance, pairs in at_places.items()
        }
        return held

    def __iter__(self) -> Iterator[str]:
        return iter(self._variables)

    def __len__(self) -> int:
        return len(self._variables)


def dataset_parties(inputs: DfoInputs, datasets: set[str]) -> dict[str, PartyPublication]:
    """Every provider and recipient on a row of `datasets`, with each `(dataset, axis)` pair that
    publishes it (`origin` as a provider, `destination` as a recipient) and the first and last
    year each dataset publishes it."""
    years: dict[str, dict[str, tuple[int, int]]] = {}
    pairs: dict[str, set[tuple[str, RoleAxis]]] = {}
    for column, axis in _PARTY_AXES.items():
        spans = inputs.coverage.group_by([column, FACET_COLUMN], use_threads=False).aggregate(
            ((FIRST_YEAR_COLUMN, "min"), (LAST_YEAR_COLUMN, "max"))
        )
        for party, facet_id, first, last in zip(
            cast("list[str]", _strings(spans[column]).to_pylist()),
            cast("list[str]", _strings(spans[FACET_COLUMN]).to_pylist()),
            cast("list[int]", spans[f"{FIRST_YEAR_COLUMN}_min"].to_pylist()),
            cast("list[int]", spans[f"{LAST_YEAR_COLUMN}_max"].to_pylist()),
            strict=True,
        ):
            dataset = inputs.facet_dataset(facet_id)
            if party == ABSENT_ENTITY or dataset not in datasets:
                continue
            widen_span(years.setdefault(party, {}), dataset, first, last)
            pairs.setdefault(party, set()).add((dataset, axis))
    return {
        party: PartyPublication(pairs=frozenset(pairs[party]), years=published)
        for party, published in years.items()
    }


class ReleaseGraphReader:
    """`dfo_data_tools.indexes.code_index.exchange.export_codes.ExportReader` over the `edges` and `nodes` parts, answering as the
    mixer's `/v2/node` reads do after `dfo_data_tools.datacommons.graph.visible_arcs.visible_mask`.

    A node counts as present when it has an edge or its `Node` row includes a name, value or types. A
    target answers as `visible_arcs.mixer_target` names it. A node whose `typeOf` or `name` has
    no edge answers from its `Node` row's types or name, as the mixer does for the nodes DFO
    authors. Values come distinct and sorted. Raises `PlatformRefusal` with code
    `dangling_edge` for an edge whose subject or object has no `nodes` row.

    It is also the `dfo_data_tools.indexes.statvar_members.types.MemberArcReader` a member walk reads for a family the
    release contains (`dfo_data_tools.release.serving.origin.ReleaseOrigin.reader`). Reads are in memory, so the
    walk's `deadline` and `individual_probe_budget` are accepted and ignored.
    """

    def __init__(self, *, edges: pa.Table, nodes: pa.Table) -> None:
        self._ids = _strings(nodes["subject_id"])
        self._id_list = cast("list[str]", self._ids.to_pylist())
        self._code = {dcid: code for code, dcid in enumerate(self._id_list)}
        names = cast("list[str | None]", nodes["name"].to_pylist())
        values = cast("list[str | None]", nodes["value"].to_pylist())
        types = cast("list[list[str] | None]", nodes["types"].to_pylist())
        self._names = names
        self._types = [tuple(sorted(found or ())) for found in types]
        self._targets = [
            mixer_target(dcid, value=value, types=found)
            for dcid, value, found in zip(self._id_list, values, self._types, strict=True)
        ]
        self._described = [
            name is not None or value is not None or bool(found)
            for name, value, found in zip(names, values, self._types, strict=True)
        ]

        visible = edges.filter(
            visible_mask(_strings(edges["predicate"]), _strings(edges["object_id"]))
        )
        predicates = _strings(visible["predicate"])
        provenances = _strings(visible["provenance"])
        self._predicates = cast("list[str]", pc.unique(predicates).sort().to_pylist())
        self._provenances = cast("list[str]", pc.unique(provenances).sort().to_pylist())
        self._predicate_code = {name: code for code, name in enumerate(self._predicates)}
        s = self._codes(_strings(visible["subject_id"]), self._ids)
        p = self._codes(predicates, pa.array(self._predicates, pa.string()))
        o = self._codes(_strings(visible["object_id"]), self._ids)
        v = self._codes(provenances, pa.array(self._provenances, pa.string()))
        order = np.lexsort((v, o, p, s))
        self._s, self._p, self._o, self._v = s[order], p[order], o[order], v[order]
        self._starts = np.searchsorted(self._s, np.arange(len(self._id_list) + 1))
        reverse_key = self._p * len(self._id_list) + self._o
        reverse = np.argsort(reverse_key, kind="stable")
        self._reverse_key = reverse_key[reverse]
        self._reverse_subject = self._s[reverse]

    @staticmethod
    def _codes(column: pa.Array, value_set: pa.Array) -> np.ndarray:
        codes = pc.index_in(column, value_set=value_set)
        if codes.null_count:
            missing = column.filter(pc.is_null(codes)).unique().to_pylist()[:5]
            raise PlatformRefusal(
                "dangling_edge", f"edges name nodes the nodes part lacks: {missing}"
            )
        return codes.to_numpy().astype(np.int64)

    def _held(self, dcid: str) -> int | None:
        code = self._code.get(dcid)
        if code is None:
            return None
        if self._starts[code + 1] > self._starts[code] or self._described[code]:
            return code
        return None

    def asserts(self, dcid: str, predicate: str) -> bool:
        """Whether an edge of `predicate` leaves `dcid`."""
        code, wanted = self._code.get(dcid), self._predicate_code.get(predicate)
        if code is None or wanted is None:
            return False
        return bool((self._p[self._starts[code] : self._starts[code + 1]] == wanted).any())

    def _subjects(self, property: str, dcid: str) -> np.ndarray:
        predicate, code = self._predicate_code.get(property), self._code.get(dcid)
        if predicate is None or code is None:
            return np.empty(0, np.int64)
        key = predicate * len(self._id_list) + code
        low, high = np.searchsorted(self._reverse_key, [key, key + 1])
        return self._reverse_subject[low:high]

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        from dfo_data_tools.datacommons.graph.wire.records import SubjectPage

        subjects = np.unique(self._subjects(property, dcid))
        for key, value in sorted((filters or {}).items()):
            subjects = np.intersect1d(subjects, self._subjects(key, value))
        dcids = sorted(self._id_list[int(code)] for code in subjects)
        return SubjectPage(dcids=tuple(dcids[:max_results]), truncated=len(dcids) > max_results)

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        out: dict[str, dict[str, tuple[str, ...]] | None] = {}
        for dcid in dcids:
            code = self._held(dcid)
            if code is None:
                out[dcid] = None
                continue
            low, high = self._starts[code], self._starts[code + 1]
            by_predicate: dict[str, set[str]] = {}
            for predicate, target in zip(
                self._p[low:high].tolist(), self._o[low:high].tolist(), strict=True
            ):
                by_predicate.setdefault(self._predicates[predicate], set()).add(
                    self._targets[target]
                )
            arcs = {}
            for prop in properties:
                found = tuple(sorted(by_predicate.get(prop, ())))
                if not found and prop == _TYPE_OF:
                    found = self._types[code]
                if not found and prop == _NAME and self._names[code]:
                    found = (cast("str", self._names[code]),)
                arcs[prop] = found
            out[dcid] = arcs
        return out

    def node_arcs_batch(self, dcids: list[str]) -> Mapping[str, dict | None]:
        out: dict[str, dict | None] = {}
        for dcid in dcids:
            code = self._held(dcid)
            if code is None:
                out[dcid] = None
                continue
            low, high = self._starts[code], self._starts[code + 1]
            arcs: dict[str, dict] = {}
            for predicate, target, provenance in zip(
                self._p[low:high].tolist(),
                self._o[low:high].tolist(),
                self._v[low:high].tolist(),
                strict=True,
            ):
                answer = self._targets[target]
                entry = {"dcid": answer} if answer == self._id_list[target] else {"value": answer}
                entry["provenanceId"] = self._provenances[provenance]
                arcs.setdefault(self._predicates[predicate], {"nodes": []})["nodes"].append(entry)
            out[dcid] = arcs
        return out


class _PartyReader:
    """The reader `export_parties` reads: the release for a party marked present (`_release_held`),
    the stored `base_parties` answer for any other."""

    def __init__(self, release: ReleaseGraphReader, *, base: Mapping[str, dict | None]) -> None:
        self._release = release
        self._base = base

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
    ) -> SubjectPage:
        return self._release.node_subjects(
            dcid, property=property, filters=filters, max_results=max_results
        )

    def node_arcs_many(
        self, dcids: Sequence[str], *, properties: Sequence[str]
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        held = {dcid for dcid in dcids if _release_held(self._release, dcid)}
        out = self._release.node_arcs_many(
            [dcid for dcid in dcids if dcid in held], properties=properties
        )
        for dcid in dcids:
            if dcid in held:
                continue
            found = self._base.get(dcid)
            out[dcid] = (
                None if found is None else {prop: tuple(found.get(prop, ())) for prop in properties}
            )
        return out

    def node_arcs_batch(self, dcids: list[str]) -> Mapping[str, dict | None]:
        return self._release.node_arcs_batch(dcids)


def _strings(column: pa.ChunkedArray) -> pa.Array:
    """`column` as one string array, decoded where it is dictionary-encoded."""
    array = column.combine_chunks()
    return array.cast(pa.string()) if pa.types.is_dictionary(array.type) else array


__all__ = [
    "GRAPH_ENDPOINT",
    "ArcReader",
    "DfoInputs",
    "DfoParts",
    "EntityPopulationOverCeiling",
    "MissingBaseParties",
    "PlaceUnits",
    "ReleaseGraphReader",
    "base_party_ids",
    "build_dfo_parts",
    "dfo_inputs",
    "read_base_parties",
    "stage_dfo_parts",
]
