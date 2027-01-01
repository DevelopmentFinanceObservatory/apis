from __future__ import annotations

from collections.abc import Mapping, Sequence

import pytest

from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, per_index
from dfo_data_tools.indexes.code_index.views.donor_classes import (
    OfficialExclusions,
    exclusions_by_provenance,
    provenance_exclusions,
)
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import CoverageManifest, FacetMetadata, RoleNames
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.release.parts.coverage import withheld_rows
from search.engine import app as search_app
from search.engine import core as search_core
from search.engine import role_options
from tests.data_tools.indexes.series_coverage.support import coverage_table
from tests.fixtures.provenance import index_provenance


@per_index
def _exclusions_by_provenance(index: CodeIndex) -> OfficialExclusions:
    """`donor_classes._grouped` caches by the identity of the last mapping it saw, so build it once
    per code index.
    """
    return exclusions_by_provenance(provenance_exclusions(index))


CoverageRow = tuple[str, str, str, str, Sequence[int]]

FIXTURE_PROVENANCE = "dc/base/CoverageFixture"


def build_coverage_index(
    rows: Sequence[CoverageRow],
    *,
    role_names: Mapping[str, RoleNames],
    facet_metadata: Mapping[str, FacetMetadata] | None = None,
    build_year: int | None = None,
) -> CoverageIndex:
    """Build an in-memory index from `rows`.

    A facet left out of `facet_metadata` gets the dataset the code index records its variables
    under, else `FIXTURE_PROVENANCE`, and the `P1Y` period every DFO import states: a facet with no
    period is a separate cadence. Donors the index excludes from a variable are withheld, as the
    release does.
    """
    table, horizon = coverage_table(rows)
    datasets: dict[str, set[str | None]] = {}
    for variable, facet_id, *_rest in rows:
        datasets.setdefault(facet_id, set()).add(index_provenance(variable))
    metadata = {
        facet_id: FacetMetadata(
            provenance_id=(next(iter(found)) if len(found) == 1 else None) or FIXTURE_PROVENANCE,
            observation_period="P1Y",
        )
        for facet_id, found in datasets.items()
    }
    metadata.update(facet_metadata or {})
    index = get_index()
    table, withheld = withheld_rows(
        table,
        {facet: held.provenance_id for facet, held in metadata.items()},
        _exclusions_by_provenance(index),
    )
    return CoverageIndex(
        table,
        role_names,
        facet_metadata=metadata,
        horizon=horizon,
        build_year=build_year,
        withheld=withheld,
    )


class FakeCoverageService:
    def __init__(self, index: CoverageIndex, *, stamp: str = "test-coverage-stamp") -> None:
        self._index = index
        self.stamp = stamp
        self._manifest = CoverageManifest(
            stamp=stamp,
            build_id=f"{stamp}-build",
            built_at="1970-01-01T00:00:00Z",
            horizon=index.horizon,
        )

    def current(self) -> CoverageIndex:
        return self._index

    def snapshot(self) -> CoverageSnapshot:
        return CoverageSnapshot(index=self._index, manifest=self._manifest, stamp=self.stamp)


def empty_coverage_snapshot(*, stamp: str = "test-coverage-stamp") -> CoverageSnapshot:
    return FakeCoverageService(build_coverage_index([], role_names={}), stamp=stamp).snapshot()


def patch_coverage(
    monkeypatch: pytest.MonkeyPatch,
    rows: Sequence[CoverageRow],
    *,
    role_names: Mapping[str, RoleNames],
    facet_metadata: Mapping[str, FacetMetadata] | None = None,
) -> CoverageIndex:
    index = build_coverage_index(rows, role_names=role_names, facet_metadata=facet_metadata)
    service = FakeCoverageService(index)
    monkeypatch.setattr(search_app, "get_coverage_service", lambda: service)
    monkeypatch.setattr(search_core, "get_coverage_service", lambda: service)
    monkeypatch.setattr(role_options, "get_coverage_service", lambda: service)
    return index
