"""Global and country counts from one origin catalogue build and one coverage index build.

A party the code index declares a total of other parties is not counted as a provider or recipient.
In the origin split an item in several groups counts in each, so the split can exceed the global
figure, while global `indicators` counts each `StatVar` once.
"""

from __future__ import annotations

import functools
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Final, cast

import numpy as np
import pyarrow as pa

from dfo_data_tools.indexes.code_index.model.multilaterals import COUNTRY_PREFIX
from dfo_data_tools.indexes.code_index.model.shared import dataset_of
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    CatalogueSnapshot,
    ProvenanceRow,
    entry_ref,
)
from dfo_data_tools.indexes.series_coverage.coverage_types import COVERAGE_ROLE_AXES, Role
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    FACET_COLUMN,
    FIRST_YEAR_COLUMN,
    LAST_YEAR_COLUMN,
)
from dfo_data_tools.indexes.series_coverage.served_variables import (
    GROUP_OF,
    ORIGIN_GROUPS,
    OriginGroup,
    served_variables,
)
from search.catalogue.artifact import (
    AidCounts,
    Counts,
    OriginCounts,
    OriginProvenances,
    OriginSplit,
    PlaceCounts,
    YearRange,
)

_ROLES: Final[tuple[Role, ...]] = ("donor", "recipient")


@dataclass(frozen=True, slots=True)
class CatalogueCounts:
    counts: Counts
    provenances: OriginProvenances
    places: Mapping[str, PlaceCounts]


@dataclass(frozen=True, slots=True)
class _BaseByCountry:
    variables: Mapping[str, int]
    sources: Mapping[str, frozenset[str]]
    index: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class _CoverageByCountry:
    """`overlap` counts the variables that are also base variables with data in the country."""

    variables: Mapping[str, int]
    overlap: Mapping[str, int]
    sources: Mapping[str, frozenset[str]]
    years: Mapping[str, YearRange]
    aid_donors: Mapping[str, int]
    aid_recipients: Mapping[str, int]
    aid: AidCounts


def catalogue_counts(
    *,
    catalogue: CatalogueSnapshot,
    coverage: CoverageIndex,
    datasets: Collection[str],
    parties: Mapping[str, PartyRow],
) -> CatalogueCounts:
    """Counts over the admitted provenances, the base variable table and every coverage row.

    A party's total status is judged per dataset (`datasets`, `PartyRow.kind_over`), so the IMF
    trust funds, a total as a provider in some datasets, count as a provider in the others.
    """
    provenances = catalogue.provenance_rows()
    source_of = {row.id: row.source.ref for row in provenances}
    base = _base_by_country(catalogue, source_of)
    held = _coverage_by_country(
        coverage,
        catalogue=catalogue,
        base=base,
        source_of=source_of,
        datasets=datasets,
        parties=parties,
    )
    countries = sorted(set(base.variables) | set(held.variables))
    no_sources: frozenset[str] = frozenset()
    places = {
        country: PlaceCounts(
            publishers=len(
                base.sources.get(country, no_sources) | held.sources.get(country, no_sources)
            ),
            variables=base.variables.get(country, 0)
            + held.variables.get(country, 0)
            - held.overlap.get(country, 0),
            aid=AidCounts(
                donors=held.aid_donors.get(country, 0),
                recipients=held.aid_recipients.get(country, 0),
                years=held.years.get(country),
            ),
        )
        for country in countries
    }
    group_indicators = served_variables(catalogue, coverage)
    group_rows: dict[OriginGroup, list[ProvenanceRow]] = {group: [] for group in ORIGIN_GROUPS}
    for row in provenances:
        group_rows[GROUP_OF[row.data_commons.id]].append(row)
    counts = Counts(
        indicators=len(set().union(*group_indicators.values())),
        datasets=len({entry_ref(row) for row in provenances}),
        publishers=len(set(source_of.values())),
        countries=len(countries),
        aid=held.aid,
        by_origin=OriginCounts(
            dfo=_origin_split(group_indicators["dfo"], group_rows["dfo"]),
            data_commons=_origin_split(
                group_indicators["data_commons"], group_rows["data_commons"]
            ),
            un=_origin_split(group_indicators["un"], group_rows["un"]),
        ),
    )
    grouped = OriginProvenances(
        dfo=sorted(row.id for row in group_rows["dfo"]),
        data_commons=sorted(row.id for row in group_rows["data_commons"]),
        un=sorted(row.id for row in group_rows["un"]),
    )
    return CatalogueCounts(counts=counts, provenances=grouped, places=places)


def _origin_split(indicators: Collection[str], rows: Collection[ProvenanceRow]) -> OriginSplit:
    return OriginSplit(
        indicators=len(indicators),
        datasets=len({entry_ref(row) for row in rows}),
        publishers=len({row.source.ref for row in rows}),
    )


def _coverage_by_country(
    coverage: CoverageIndex,
    *,
    catalogue: CatalogueSnapshot,
    base: _BaseByCountry,
    source_of: Mapping[str, str],
    datasets: Collection[str],
    parties: Mapping[str, PartyRow],
) -> _CoverageByCountry:
    provenance_of = {
        facet_id: meta.provenance_id for facet_id, meta in coverage.facet_metadata.items()
    }
    # A declared dataset's facets include member provenances, whose rows count under its id.
    dataset_by_facet = {
        facet_id: dataset_of(provenance)
        for facet_id, provenance in provenance_of.items()
        if provenance is not None
    }
    aid_facets = frozenset(
        facet_id for facet_id, dataset in dataset_by_facet.items() if dataset in datasets
    )

    sources: dict[str, set[str]] = defaultdict(set)
    spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
    aid_spans: list[tuple[int, int]] = []
    for role in _ROLES:
        by_facet = coverage.grouped(by=(role, "facet_id"))
        for place, facet, first, last in zip(
            _strings(by_facet[role]),
            _strings(by_facet[FACET_COLUMN]),
            _ints(by_facet[FIRST_YEAR_COLUMN]),
            _ints(by_facet[LAST_YEAR_COLUMN]),
            strict=True,
        ):
            if facet in aid_facets:
                aid_spans.append((first, last))
            if not place.startswith(COUNTRY_PREFIX):
                continue
            provenance = provenance_of.get(facet)
            if provenance is not None and provenance in source_of:
                sources[place].add(source_of[provenance])
            if facet in aid_facets:
                spans[place].append((first, last))

    # Pairs repeat a party across many rows.
    @functools.cache
    def counted(dcid: str, role: Role, dataset: str) -> bool:
        # A one-role variable's rows have `ABSENT_ENTITY` on the role it lacks.
        if dcid == ABSENT_ENTITY:
            return False
        party = parties.get(dcid)
        return party is None or party.kind_over(COVERAGE_ROLE_AXES[role], (dataset,)) != "total"

    by_pair_facet = coverage.grouped(by=(*_ROLES, "facet_id"))
    donors: set[str] = set()
    recipients: set[str] = set()
    flows: set[tuple[str, str]] = set()
    for donor, recipient, facet in zip(
        _strings(by_pair_facet["donor"]),
        _strings(by_pair_facet["recipient"]),
        _strings(by_pair_facet[FACET_COLUMN]),
        strict=True,
    ):
        if facet not in aid_facets:
            continue
        dataset = dataset_by_facet[facet]
        donor_counted = counted(donor, "donor", dataset)
        recipient_counted = counted(recipient, "recipient", dataset)
        if donor_counted:
            donors.add(donor)
        if recipient_counted:
            recipients.add(recipient)
        if donor_counted and recipient_counted:
            flows.add((donor, recipient))

    variables, overlap = _variables_by_country(coverage, catalogue=catalogue, base=base)
    return _CoverageByCountry(
        variables=variables,
        overlap=overlap,
        sources={place: frozenset(named) for place, named in sources.items()},
        years={place: years for place, held in spans.items() if (years := _years(held))},
        aid_donors=Counter(recipient for _, recipient in flows),
        aid_recipients=Counter(donor for donor, _ in flows),
        aid=AidCounts(donors=len(donors), recipients=len(recipients), years=_years(aid_spans)),
    )


def _variables_by_country(
    coverage: CoverageIndex, *, catalogue: CatalogueSnapshot, base: _BaseByCountry
) -> tuple[dict[str, int], dict[str, int]]:
    place_ids: dict[str, int] = {}
    variable_ids: dict[str, int] = {}
    held: list[tuple[np.ndarray, np.ndarray]] = []
    for role in _ROLES:
        by_variable = coverage.grouped(by=(role, "variable"))
        held.append(
            (_ids(by_variable[role], place_ids), _ids(by_variable["variable"], variable_ids))
        )
    place_names = list(place_ids)
    countries = np.array(
        [place_id for place, place_id in place_ids.items() if place.startswith(COUNTRY_PREFIX)],
        dtype=np.int64,
    )
    width = max(len(variable_ids), 1)
    keys = np.unique(
        np.concatenate(
            [
                places[np.isin(places, countries)] * width + variables[np.isin(places, countries)]
                for places, variables in held
            ]
        )
    )
    counts = np.bincount(keys // width, minlength=len(place_names))
    variables = {place_names[i]: int(count) for i, count in enumerate(counts) if count}

    base_variables = catalogue.tables.base_variables
    names = list(variable_ids)
    shared = np.array(
        [variable_id for name, variable_id in variable_ids.items() if name in base_variables],
        dtype=np.int64,
    )
    overlap: Counter[str] = Counter()
    for key in keys[np.isin(keys % width, shared)].tolist():
        place = place_names[key // width]
        bit = base.index.get(place)
        if bit is not None and base_variables[names[key % width]].places >> bit & 1:
            overlap[place] += 1
    return variables, overlap


def _base_by_country(catalogue: CatalogueSnapshot, source_of: Mapping[str, str]) -> _BaseByCountry:
    tables = catalogue.tables
    index = {
        place: bit
        for bit, place in enumerate(tables.scan_places)
        if place.startswith(COUNTRY_PREFIX)
    }
    place_at = {bit: place for place, bit in index.items()}
    country_mask = sum(1 << bit for bit in place_at)
    variables: Counter[str] = Counter()
    for entry in tables.base_variables.values():
        variables.update(place_at[bit] for bit in _set_bits(entry.places & country_mask))
    sources: dict[str, set[str]] = defaultdict(set)
    for provenance, places in tables.provenance_places.items():
        source = source_of.get(provenance)
        if source is None:
            continue
        for bit in _set_bits(places & country_mask):
            sources[place_at[bit]].add(source)
    return _BaseByCountry(
        variables=variables,
        sources={place: frozenset(named) for place, named in sources.items()},
        index=index,
    )


def _set_bits(bits: int) -> Iterator[int]:
    while bits:
        lowest = bits & -bits
        yield lowest.bit_length() - 1
        bits ^= lowest


def _strings(column: pa.ChunkedArray) -> list[str]:
    return cast("list[str]", column.cast(pa.string()).to_pylist())


def _ints(column: pa.ChunkedArray) -> list[int]:
    return cast("list[int]", column.to_pylist())


def _ids(column: pa.ChunkedArray, ids: dict[str, int]) -> np.ndarray:
    """Read dictionary codes, so no string is built per row."""
    array = cast("pa.DictionaryArray", column.combine_chunks())
    lookup = np.array(
        [
            ids.setdefault(value, len(ids))
            for value in cast("list[str]", array.dictionary.to_pylist())
        ],
        dtype=np.int64,
    )
    return lookup[array.indices.to_numpy()]


def _years(spans: Iterable[tuple[int, int]]) -> YearRange | None:
    spans = list(spans)
    if not spans:
        return None
    return YearRange(first=min(first for first, _ in spans), last=max(last for _, last in spans))


__all__ = ["CatalogueCounts", "catalogue_counts"]
