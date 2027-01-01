"""Keep an index member's facets to the dataset elected for its family.

Every Search reader of a member's facets filters and reads them through these functions, with the
same tests as a mint, so no door states or admits a facet that a mint of the Spec would not serve.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from dfo_apis.search.retrieval.clients.sdmx import RoleFacetCandidate
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.materialise.facets.candidates import DatasetCandidate, ElectedDataset

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts

type ElectedDatasets = Mapping[str, ElectedDataset]
NO_DATASETS: ElectedDatasets = {}


class _Sourced(Protocol):
    @property
    def provenance_id(self) -> str | None: ...


def provenance_axis(candidate: _Sourced) -> str | None:
    """The declared dataset of `candidate`'s provenance, or the provenance itself for a plain table."""
    provenance = candidate.provenance_id
    return None if provenance is None else get_index().dataset_of(provenance)


def elected_datasets(member_facts: Mapping[str, MemberFacts] | None) -> dict[str, ElectedDataset]:
    return {
        sv: dataset
        for sv, facts in (member_facts or {}).items()
        if (dataset := facts.read_dataset()) is not None
    }


def publishes(datasets: ElectedDatasets, stat_var: str, candidate: _Sourced) -> bool:
    """Whether `stat_var`'s elected dataset publishes `candidate`, or it has none."""
    dataset = datasets.get(stat_var)
    return dataset is None or dataset.publishes(candidate.provenance_id)


def published[C: (Facet, RoleFacetCandidate)](
    datasets: ElectedDatasets, stat_var: str, candidates: Iterable[C]
) -> list[C]:
    """The `candidates` that `stat_var`'s elected dataset publishes, read as a mint reads them, so a
    pin of the dataset id admits them.
    """
    return [_read(c) for c in candidates if publishes(datasets, stat_var, c)]


def _read[C: (Facet, RoleFacetCandidate)](candidate: C) -> C:
    if isinstance(candidate, RoleFacetCandidate):
        return candidate
    dataset = provenance_axis(candidate)
    if dataset == candidate.provenance_id or dataset == candidate.dataset_id:
        return candidate
    return replace(candidate, dataset_id=dataset)


def published_by_stat_var[C: (Facet, RoleFacetCandidate)](
    datasets: ElectedDatasets, candidates: Mapping[str, Iterable[C]]
) -> dict[str, list[C]]:
    return {sv: published(datasets, sv, found) for sv, found in candidates.items()}


def check_elected_datasets(
    datasets: ElectedDatasets, candidates: Mapping[str, Iterable[DatasetCandidate]]
) -> None:
    """Raise `DatasetDisagreementError` for a member the mint refuses.

    `candidates` must have every facet of each served member at the bound entities, over every year,
    as the mint's probe reads them.
    """
    for stat_var, found in candidates.items():
        if (dataset := datasets.get(stat_var)) is not None:
            dataset.published(stat_var, found)
