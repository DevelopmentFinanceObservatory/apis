"""The coverage and source names route 4 projects for a definite part (`projection._part`)."""

from __future__ import annotations

from typing import Any

import pytest

from dfo_apis.v2.answer import projection

_EXACT_COVERAGE = {"kind": "exact", "observation_count": 12}


def _projected(resolved: dict[str, Any]) -> dict[str, Any]:
    part = {"status": "definite", "spec": {"resolved": resolved}}
    return projection._part(0, part, None, alone=True, partial=False)


@pytest.mark.parametrize(
    ("download", "counts"),
    [
        (
            {"rows": 0, "rows_exact": True, "series": 0},
            {"rows": 0, "rows_exact": True, "series": 0},
        ),
        ({"rows": None, "rows_exact": False, "series": None}, {"rows_exact": False}),
        (None, {"rows": 12, "rows_exact": True}),
    ],
    ids=["zero-rows", "unknown-rows", "no-download"],
)
def test_coverage_counts_rows_from_the_download_alone_when_it_has_one(
    download: dict[str, Any] | None, counts: dict[str, Any]
) -> None:
    resolved: dict[str, Any] = {"coverage": _EXACT_COVERAGE}
    if download is not None:
        resolved["download"] = download
    coverage = _projected(resolved)["coverage"]
    assert {k: coverage[k] for k in ("rows", "rows_exact", "series") if k in coverage} == counts


def test_a_part_with_no_provenance_facet_names_every_source_it_serves() -> None:
    resolved = {
        "facets": {"provenance": {"basis": "per_series"}},
        "trace": {
            "resolved_sources": [
                {"ref": "dc/p/crs", "label": "CRS"},
                {"ref": "dc/p/iati", "label": "IATI"},
            ]
        },
    }
    names = _projected(resolved)["names"]
    assert [(n["node"], n["role"]) for n in names if n["kind"] == "source"] == [
        ("dc/p/crs", "served"),
        ("dc/p/iati", "served"),
    ]
