"""`served_variables` and `variable_rows` over the origin catalogue sample build and the coverage
fixture: the served set agrees with the catalogue counts, each row's label, origins, datasets
and sources, and each Dataset's rows hold what the members route lists for it."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from dfo_apis.graph.operations import members
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    BaseVariable,
    CardFacts,
    CatalogueSnapshot,
    DatasetRef,
    SourceDocumentation,
    UnTables,
    entry_ref,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from dfo_data_tools.indexes.series_coverage.served_variables import (
    ORIGIN_GROUPS,
    VariableRow,
    served_variables,
    variable_rows,
)
from search.catalogue.counts import catalogue_counts
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import provenance_row
from tests.data_tools.indexes.origin_catalogue.support import (
    CRS,
    CRS_VARIABLE,
    EUROSTAT_GDP,
    GDP,
    POPULATION,
    UN_VARIABLE,
    UN_VARIABLE_FEMALE,
    UN_WHO,
    WDI,
    WDI_DATASET,
    sample_un_mirror,
)
from tests.data_tools.indexes.series_coverage.support import V1, V2, V3, V5, build_test_index
from tests.data_tools.materialise._ledger import (
    LEDGER,
    NORTH,
    PLAIN,
    SOLO,
    SOLO_MEMBER,
    SOUTH,
    ledger_index,
)
from tests.data_tools.release.support import origin_release
from tests.search_catalogue.support import origin_snapshot


def _snapshot(base: Path) -> CatalogueSnapshot:
    return replace(origin_snapshot(base), un=UnTables(mirror=sample_un_mirror()))


def _with_un_variable_as_base(snapshot: CatalogueSnapshot) -> CatalogueSnapshot:
    variables = {
        **snapshot.tables.base_variables,
        UN_VARIABLE: BaseVariable(provenances=(WDI,), places=0),
    }
    return replace(snapshot, tables=replace(snapshot.tables, base_variables=variables))


@pytest.mark.parametrize(
    ("catalogue_of", "coverage_provenance"),
    [
        pytest.param(lambda snapshot: snapshot, None, id="coverage-on-dfo"),
        pytest.param(lambda snapshot: snapshot, WDI, id="coverage-on-base"),
        pytest.param(lambda snapshot: snapshot, UN_WHO, id="coverage-on-un"),
        pytest.param(
            lambda snapshot: replace(snapshot, un_system_enabled=False), UN_WHO, id="un-off"
        ),
        pytest.param(_with_un_variable_as_base, None, id="base-and-un"),
    ],
)
def test_the_rows_serve_what_the_catalogue_counts(tmp_path, catalogue_of, coverage_provenance):
    catalogue = catalogue_of(_snapshot(tmp_path))
    coverage = build_test_index(provenance=coverage_provenance)
    counts = catalogue_counts(
        catalogue=catalogue, coverage=coverage, datasets=set(), parties={}
    ).counts

    rows = variable_rows(
        catalogue=catalogue, coverage=coverage, index=get_index(), dataset_sources={}
    ).rows

    assert len(rows) == counts.indicators
    by_group = {group: {row.ref for row in rows if group in row.origins} for group in ORIGIN_GROUPS}
    assert by_group == served_variables(catalogue, coverage)
    assert [len(by_group[group]) for group in ORIGIN_GROUPS] == [
        counts.by_origin.dfo.indicators,
        counts.by_origin.data_commons.indicators,
        counts.by_origin.un.indicators,
    ]


_SOURCE_A = "dc/s/SourceA"
_SOURCE_B = "dc/s/SourceB"


def test_each_row_carries_its_label_origins_datasets_and_sources(tmp_path):
    out = variable_rows(
        catalogue=_snapshot(tmp_path),
        coverage=build_test_index(),
        index=get_index(),
        dataset_sources={EUROSTAT_GDP: [_SOURCE_B, _SOURCE_A], WDI_DATASET: [_SOURCE_B]},
    )

    assert out.rows == (
        # Named in the base arc table, held by WDI under its Dataset and by Eurostat.
        VariableRow(
            ref=GDP,
            label="Gross domestic product",
            origins=("data_commons",),
            datasets=(EUROSTAT_GDP, WDI_DATASET),
            sources=(_SOURCE_A, _SOURCE_B),
        ),
        # A DFO variable the bound release does not hold, and the code index lists under no
        # dataset.
        VariableRow(ref=CRS_VARIABLE, label=None, origins=("dfo",), datasets=(), sources=()),
        # Held and empty: no name, though no graph read could give one.
        VariableRow(
            ref=POPULATION,
            label=None,
            origins=("dfo", "data_commons"),
            datasets=(WDI_DATASET,),
            sources=(_SOURCE_B,),
        ),
        # Coverage variables on the CRS facets, which no arc table holds.
        *(
            VariableRow(ref=dcid, label=None, origins=("dfo",), datasets=(CRS,), sources=())
            for dcid in sorted((V1, V2, V3, V5))
        ),
        VariableRow(
            ref=UN_VARIABLE,
            label="Under-five mortality rate",
            origins=("un",),
            datasets=(UN_WHO,),
            sources=(),
        ),
        VariableRow(
            ref=UN_VARIABLE_FEMALE,
            label="Under-five mortality rate [Sex=Female]",
            origins=("un",),
            datasets=(UN_WHO,),
            sources=(),
        ),
    )
    # The CRS variable and the four coverage variables.
    assert out.unlabelled == 5


def test_a_dfo_variable_the_release_holds_takes_the_release_s_name(tmp_path):
    released = {
        CRS_VARIABLE: {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": "Released ODA"}]},
        }
    }
    with bound_release(origin_release(released)):
        out = variable_rows(
            catalogue=_snapshot(tmp_path),
            coverage=build_test_index(),
            index=get_index(),
            dataset_sources={},
        )

    row = next(row for row in out.rows if row.ref == CRS_VARIABLE)
    assert row.label == "Released ODA"
    assert out.unlabelled == 4


def test_a_withheld_coverage_variable_has_no_row(tmp_path):
    """V1 is withheld, so its coverage rows serve it in no group and it has no row."""
    snapshot = _snapshot(tmp_path)
    withheld = snapshot.tables.withheld_variables | {V1}
    catalogue = replace(snapshot, tables=replace(snapshot.tables, withheld_variables=withheld))

    out = variable_rows(
        catalogue=catalogue, coverage=build_test_index(), index=get_index(), dataset_sources={}
    )

    assert V1 not in {row.ref for row in out.rows}


_UNLISTED = "dataset/Unlisted"
"""A provenance the code index lists variables under but declares no dataset for, and
the catalogue holds no row of."""

_PLAIN_PARENT = "dc/d/PlainParent"
"""The catalogue's Dataset of the plain table."""


def ledger_code_index() -> CodeIndex:
    """`ledger_index` with variables under each of its datasets and under `_UNLISTED`."""
    index = ledger_index()
    base = get_index().statvars[0]
    held = {
        "Ledger_A": LEDGER,
        "Ledger_B": LEDGER,
        "Solo_A": SOLO,
        "Plain_A": PLAIN,
        "Unlisted_A": _UNLISTED,
    }
    return CodeIndex(
        stamp=index.stamp,
        declarations=(),
        codes=(),
        statvars=tuple(
            replace(base, dcid=dcid, datasets=(dataset,)) for dcid, dataset in held.items()
        ),
        datasets=tuple(index.datasets.values()),
        dataset_members={dataset: index.provenances_of(dataset) for dataset in index.datasets},
    )


def ledger_catalogue(
    base: Path, index: CodeIndex, *, north: str = LEDGER, south: str = LEDGER
) -> CatalogueSnapshot:
    """The sample build with the Ledger's members under the Datasets `north` and `south`, the
    graph Dataset by default, the plain table under `_PLAIN_PARENT`, a Dataset the code index
    does not declare, all DFO's, and every variable of `index` a DFO variable."""
    snapshot = _snapshot(base)
    rows = [
        *(
            replace(provenance_row(member, DFO), dataset=DatasetRef(ref=dataset, label=dataset))
            for member, dataset in ((NORTH, north), (SOUTH, south), (SOLO_MEMBER, SOLO))
        ),
        replace(
            provenance_row(PLAIN, DFO), dataset=DatasetRef(ref=_PLAIN_PARENT, label=_PLAIN_PARENT)
        ),
    ]
    entries = {entry_ref(row) for row in rows}
    tables = replace(
        snapshot.tables,
        provenances={**snapshot.tables.provenances, **{row.id: row for row in rows}},
        dfo_variables=snapshot.tables.dfo_variables | {row.dcid for row in index.statvars},
        dataset_facts={**snapshot.tables.dataset_facts, **dict.fromkeys(entries, CardFacts())},
        source_documentation={
            **snapshot.tables.source_documentation,
            **{entry: SourceDocumentation(provenances=()) for entry in entries},
        },
    )
    return replace(snapshot, tables=tables)


@pytest.fixture
def fresh_catalogue_lists() -> Iterator[None]:
    """The members door caches its lists per catalogue build id, which the sample shares."""
    members.catalogue_lists.cache_clear()
    yield
    members.catalogue_lists.cache_clear()


@pytest.mark.usefixtures("fresh_catalogue_lists")
def test_each_dataset_s_rows_hold_what_the_members_route_lists(tmp_path):
    index = ledger_code_index()
    catalogue = ledger_catalogue(tmp_path, index)

    with bound_catalogue(catalogue):
        out = variable_rows(
            catalogue=catalogue, coverage=build_test_index(), index=index, dataset_sources={}
        )
        # Each source-index entry, and each code index dataset the catalogue holds no row of.
        datasets = {
            *members.catalogue_lists(catalogue.build_id).provenances_by_dataset,
            *(d for d in index.variables_by_provenance if catalogue.provenance(d) is None),
        }
        listed = {dataset: members.variables(dataset, index).rows for dataset in datasets}

    rows = {row.ref: row for row in out.rows}
    # Each Dataset holds every member of each declared dataset it holds one of.
    assert out.split_entries == {}
    assert listed[LEDGER] == ("Ledger_A", "Ledger_B")
    assert listed[_PLAIN_PARENT] == ("Plain_A",)
    assert rows["Plain_A"].datasets == (_PLAIN_PARENT,)
    assert rows["Unlisted_A"].datasets == (_UNLISTED,)
    for dataset, variables in listed.items():
        assert {v for v in variables if dataset not in rows[v].datasets} == set(), dataset


@pytest.mark.parametrize(
    ("source_of", "ledger_sources"),
    [
        pytest.param({"north": "dc/s/A", "south": "dc/s/A"}, ("dc/s/A",), id="one-source"),
        pytest.param({"north": "dc/s/A", "south": "dc/s/B"}, (), id="two-sources"),
    ],
)
def test_a_dataset_holding_some_members_of_a_declared_dataset_takes_none_of_its_variables(
    tmp_path, source_of, ledger_sources
):
    """The catalogue splits the Ledger's members across two Datasets. The code index holds the
    Ledger's variables and not which member holds each, so neither Dataset takes them, as
    the members route refuses both. They are listed under the Ledger's own id, where the
    members route lists them. The id takes the sources every member sits under."""
    index = ledger_code_index()
    north, south = "dc/d/LedgerNorthOnly", "dc/d/LedgerSouthOnly"
    catalogue = ledger_catalogue(tmp_path, index, north=north, south=south)

    out = variable_rows(
        catalogue=catalogue,
        coverage=build_test_index(),
        index=index,
        dataset_sources={north: [source_of["north"]], south: [source_of["south"]]},
    )

    rows = {row.ref: row for row in out.rows}
    assert out.split_entries == {north: LEDGER, south: LEDGER}
    assert rows["Ledger_A"].datasets == rows["Ledger_B"].datasets == (LEDGER,)
    assert rows["Ledger_A"].sources == rows["Ledger_B"].sources == ledger_sources
    assert rows["Solo_A"].datasets == (SOLO,)


def test_a_un_variable_also_in_the_base_tables_takes_its_agency_s_entries(tmp_path):
    """`UN_VARIABLE` is a base variable of WDI and a WHO variable, and its sibling is WHO's only.
    The agency's entries come from the UN provenance rows."""
    out = variable_rows(
        catalogue=_with_un_variable_as_base(_snapshot(tmp_path)),
        coverage=build_test_index(),
        index=get_index(),
        dataset_sources={WDI_DATASET: [_SOURCE_B], UN_WHO: [_SOURCE_A]},
    )

    rows = {row.ref: (row.datasets, row.sources) for row in out.rows}
    assert rows[UN_VARIABLE] == (tuple(sorted((UN_WHO, WDI_DATASET))), (_SOURCE_A, _SOURCE_B))
    assert rows[UN_VARIABLE_FEMALE] == ((UN_WHO,), (_SOURCE_A,))
