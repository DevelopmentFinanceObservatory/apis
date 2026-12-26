"""`latest_ends`: whether a change ends in the newest year its sources report, by the release that
serves the request."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.v2_versions import Lineage
from dfo_apis.v2.latest_ends import read_traces, with_latest_ends
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

_AID, _DEBT, _NO_MANIFEST = "cv_aid", "cv_debt", "cv_no_manifest"


def _base(version_id: str, variable: str, source: str) -> Lineage:
    trace = {
        "facets": [{"axis": "provenance", "ref": source}],
        "resolved_stat_vars": [{"ref": f"dcid:{variable}", "observation_count": 3}],
    }
    return Lineage(version_id=version_id, has_manifest=True, trace=trace, inputs={})


def _calculation(version_id: str, **inputs: str) -> Lineage:
    return Lineage(version_id=version_id, has_manifest=False, trace=None, inputs=inputs)


_LINEAGES = {
    each.version_id: each
    for each in (
        _base(_AID, "aid", "Aid"),
        _base(_DEBT, "debt", "Debt"),
        _calculation("cv_share", part=_AID, whole=_DEBT),
        _calculation(_NO_MANIFEST),
    )
}


def _runtime(years: dict[str, int]) -> Any:
    """A runtime whose release covers each variable of `years` to its year."""
    coverage = build_coverage_index(
        [(name, name, ABSENT_ENTITY, "country/KEN", [2015, last]) for name, last in years.items()],
        role_names={name: RoleNames(donor=None, recipient="recipient") for name in years},
        facet_metadata={name: FacetMetadata(provenance_id=name.capitalize()) for name in years},
    )
    deps = SimpleNamespace(coverage=FakeCoverageService(coverage))
    return SimpleNamespace(request_scope=nullcontext, definition_deps=lambda: deps)


@pytest.mark.parametrize(
    ("read", "years", "end_is_latest"),
    [
        pytest.param(_AID, {"aid": 2024}, True, id="the-newest-year"),
        pytest.param(_AID, {"aid": 2025}, False, id="a-later-release-has-a-later-year"),
        pytest.param(_AID, {"debt": 2024}, False, id="a-variable-the-release-lacks"),
        pytest.param("cv_share", {"aid": 2023, "debt": 2024}, True, id="a-calculation"),
        pytest.param("cv_share", {"aid": 2024, "debt": 2025}, False, id="one-source-goes-on"),
        pytest.param(_NO_MANIFEST, {"aid": 2024}, False, id="a-base-that-records-no-trace"),
        pytest.param("cv_gone", {"aid": 2024}, False, id="a-version-with-no-row"),
    ],
)
def test_the_end_is_latest_by_the_release_that_serves_the_version(
    monkeypatch: pytest.MonkeyPatch, read: str, years: dict[str, int], end_is_latest: bool
) -> None:
    monkeypatch.setattr(
        v2_versions,
        "get_lineages",
        lambda _tx, ids: {each: _LINEAGES[each] for each in ids if each in _LINEAGES},
    )
    entry = {"step": "total", "inputs": ["read"], "window_end": "2024"}
    version = SimpleNamespace(
        facts={"one_year_members": [entry]}, inputs={"read": read, "other": _DEBT}
    )

    traces = read_traces(cast(Any, None), cast(Any, version))
    body = with_latest_ends({"one_year_members": [entry]}, traces, runtime=_runtime(years))

    assert body["one_year_members"] == [{**entry, "end_is_latest": end_is_latest}]
