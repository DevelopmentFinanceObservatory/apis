"""`index_family` and `dataset_declares_roles` must decide the role grid as the rule in
`statvar_members.role_grid` does. Sampled cells use a fixed seed.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterable, Iterator

import pytest

from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.members import (
    FamilyQuery,
    antichain_minimal_rows,
    dataset_declares_roles,
    index_family,
)
from tests.data_tools.indexes.statvar_members.role_grid import (
    BOUND_KEYS,
    DATASET_CASES,
    DESTINATION,
    LABELS,
    NESTED,
    ONE_ROLE_SET,
    OPEN_HONOURED,
    OPEN_UNPLACED,
    OPEN_UNTWINNED,
    SYNTHETIC,
    Cell,
    Election,
    Population,
    SharedCell,
    count_by_case,
    count_by_label,
    declares,
    fixture_index,
    fixture_populations,
    sampled_fixture_cells,
    shared_cells,
    shared_index,
    synthetic_cells,
    synthetic_index,
)

_DAC1 = "provenance/OECDDAC1"
_SAMPLED_SLOTS = 12


def _sampled_fixture_cells() -> tuple[Cell, ...]:
    return sampled_fixture_cells(_SAMPLED_SLOTS)


_GRIDS = {"fixture": _sampled_fixture_cells, "synthetic": synthetic_cells}
_GRID_LABELS = {
    "fixture": (ONE_ROLE_SET, NESTED, OPEN_HONOURED, OPEN_UNPLACED, OPEN_UNTWINNED),
    "synthetic": LABELS,
}


def _index_of(grid: str, population: Population) -> CodeIndex:
    return fixture_index() if grid == "fixture" else synthetic_index(population.name)


def _query(cell: Cell | SharedCell, source: str | None) -> FamilyQuery:
    five_tuple = cell.population.five_tuple if isinstance(cell, Cell) else cell.family.five_tuple
    return FamilyQuery(
        five_tuple=five_tuple,
        slots=cell.slots,
        source=source,
        role_keys=cell.bound,
        open_role_keys=cell.open_keys,
    )


def _resolved(index: CodeIndex, query: FamilyQuery):
    family = index_family(index, query)
    if family is None:
        return None
    return (
        family.provenance,
        frozenset(row.dcid for row in family.rows),
        frozenset(row.dcid for row in antichain_minimal_rows(index, family.rows)),
        family.tied,
        family.role_keys,
    )


def _agrees(resolved, dataset: str, expected: Election) -> bool:
    if resolved is None:
        return False
    provenance, family, members, tied, keys = resolved
    if (provenance, family, tied, keys) != (dataset, expected.family, expected.tied, expected.keys):
        return False
    return expected.tied or members == expected.members


@pytest.mark.parametrize("grid", _GRIDS)
def test_each_grid_holds_the_labels_its_cases_name(grid: str):
    counts = count_by_label(_GRIDS[grid]())
    print(f"{grid}: {counts}")

    assert {label for label, count in counts.items() if count} == set(_GRID_LABELS[grid])


@pytest.mark.parametrize(
    ("grid", "label"),
    [
        pytest.param(grid, label, id=f"{grid}: {label}")
        for grid, labels in _GRID_LABELS.items()
        for label in labels
    ],
)
def test_index_family_returns_the_family_the_rule_elects(grid: str, label: str):
    found = [cell for cell in _GRIDS[grid]() if cell.expected.label == label]
    assert found, f"the {grid} grid holds no cell labelled {label!r}"

    differences = [
        f"{'named' if named else 'unnamed'}: {cell}"
        for cell in found
        for named in (True, False)
        if not _agrees(
            _resolved(
                _index_of(grid, cell.population),
                _query(cell, cell.population.dataset if named else None),
            ),
            cell.population.dataset,
            cell.expected,
        )
    ]

    assert not differences, (
        f"{len(differences)} of {2 * len(found)} queries differ; first: {differences[:1]}"
    )


def test_the_shared_grid_holds_every_case_of_the_dataset_rule():
    """Each step of the dataset rule decides at least one cell."""
    counts = count_by_case(shared_cells())
    print(f"shared: {counts}")

    assert all(counts[case] for case in DATASET_CASES), counts


@pytest.mark.parametrize("case", DATASET_CASES)
def test_index_family_elects_the_dataset_the_rule_elects_among_several(case: str):
    """With the family, tie and keys of the elected dataset's reading."""
    found = [cell for cell in shared_cells() if cell.expected.case == case]

    differences = [
        str(cell)
        for cell in found
        if not _agrees(
            _resolved(shared_index(cell.family.name), _query(cell, None)),
            cell.expected.dataset,
            cell.expected.election,
        )
    ]

    assert not differences, f"{len(differences)} of {len(found)} differ; first: {differences[:1]}"


def test_index_family_reads_a_named_dataset_of_several_on_its_own_rows():
    differences = []
    for cell in shared_cells():
        index = shared_index(cell.family.name)
        for dataset in cell.family.datasets:
            resolved = _resolved(index, _query(cell, dataset))
            expected = cell.named(dataset)
            if expected is None:
                agrees = resolved is not None and resolved[:2] == (None, frozenset())
            else:
                agrees = _agrees(resolved, dataset, expected)
            if not agrees:
                differences.append(f"{dataset}: {cell}")

    assert not differences, f"{len(differences)} differ; first: {differences[:1]}"


def _queries(grid: str) -> Iterator[tuple[CodeIndex, FamilyQuery, str]]:
    if grid == "shared":
        for shared in shared_cells():
            index = shared_index(shared.family.name)
            for source in (None, *shared.family.datasets):
                yield index, _query(shared, source), f"{source}: {shared}"
        return
    for cell in _GRIDS[grid]():
        index = _index_of(grid, cell.population)
        for source in (None, cell.population.dataset):
            yield index, _query(cell, source), f"{source}: {cell}"


@pytest.mark.parametrize("grid", [*_GRIDS, "shared"])
def test_asking_again_with_only_the_joined_open_keys_elects_the_same_family(grid: str):
    """Search mints an identity with those open keys, so the mint reads the members Search answered
    from.
    """
    asked = 0
    differences = []
    for index, query, name in _queries(grid):
        family = index_family(index, query)
        if family is None:
            continue
        asked += 1
        joined = dataclasses.replace(query, open_role_keys=family.role_keys - query.role_keys)
        if index_family(index, joined) != family:
            differences.append(name)

    assert asked
    assert not differences, f"{len(differences)} of {asked} differ; first: {differences[:1]}"


def _declared(
    grid: str, population: Population, key_sets: Iterable[Collection[str]] = BOUND_KEYS
) -> list[tuple[bool, bool, str]]:
    index = _index_of(grid, population)
    family = next(
        family
        for family in index.families_by_five_tuple[population.five_tuple]
        if population.dataset in family.datasets
    )
    return [
        (
            dataset_declares_roles(index, family, population.dataset, keys),
            declares(population.rows, keys, readings=population.readings),
            f"{population.name} {sorted(keys)}",
        )
        for keys in map(frozenset, key_sets)
    ]


def test_each_fixture_dataset_declares_the_keys_the_rule_says():
    """Some fixture datasets declare a set of keys and others do not."""
    answers = [
        answer
        for population in fixture_populations(fixture_index())
        for answer in _declared("fixture", population)
    ]

    assert {ruled for _declared_, ruled, _keys in answers} == {True, False}
    assert not [keys for declared, ruled, keys in answers if declared != ruled]


def test_no_fixture_dac1_family_declares_a_recipient():
    """DAC1 publishes provider totals, two of them flows to one recipient."""
    answers = [
        (declared, ruled)
        for population in fixture_populations(fixture_index())
        if population.dataset == _DAC1
        for declared, ruled, _keys in _declared("fixture", population, ({DESTINATION},))
    ]

    assert answers
    assert set(answers) == {(False, False)}


@pytest.mark.parametrize("name", [population.name for population in SYNTHETIC])
def test_each_synthetic_dataset_declares_the_keys_the_rule_says(name: str):
    """A dataset declares keys when a row it reads with nothing bound, or its twin, places them."""
    population = next(found for found in SYNTHETIC if found.name == name)

    answers = _declared("synthetic", population)

    assert len(answers) == len(BOUND_KEYS)
    assert not [keys for declared, ruled, keys in answers if declared != ruled]
