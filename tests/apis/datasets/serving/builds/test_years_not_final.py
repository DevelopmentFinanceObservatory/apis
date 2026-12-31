"""The figures of a version that are not final (`years_not_final`)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.datasets.models.manifest import CoverageModel, Manifest
from dfo_apis.datasets.serving.builds.build import _not_final_cautions
from dfo_apis.datasets.serving.builds.facts import coverage_facts
from tests.apis.v2.support import schema_errors

_SOURCE = "provenance/WorldBankIDS"
_SHARE = {"basis": "value", "share": 0.12, "against": 2024}


def _manifest(*runs: tuple[str, bool, int, int]) -> Manifest:
    held = [
        {
            "kind": kind,
            "served": served,
            "source": _SOURCE,
            "source_name": "World Bank IDS",
            "start_year": start,
            "end_year": end,
            "reported_share": _SHARE if kind == "partial" else None,
        }
        for kind, served, start, end in runs
    ]
    coverage = CoverageModel.model_validate({"rows": 7, "dimensions": [], "held_back": held})
    return cast(Manifest, SimpleNamespace(coverage=coverage))


def _cautions(
    manifest: Manifest, *, span: tuple[int, int] = (2024, 2030), **converted: Any
) -> list[dict[str, Any]]:
    """The warnings of a build with rows in the years `span`. `converted` are the examples and the
    years of the figures a conversion priced at projected rates."""
    entry = {"projected": {"count": len(converted), "examples": converted.get("examples", [])}}
    found = _not_final_cautions(
        {"coverage": {"from": span[0], "to": span[1]}},
        described=cast(Any, SimpleNamespace(manifest=manifest)),
        result=cast(
            Any,
            SimpleNamespace(
                trace=SimpleNamespace(to_dict=lambda: {"conversion": [entry]}),
                member_conversion_records={
                    "a": None,
                    "b": SimpleNamespace(projected_years=converted.get("years", ())),
                },
            ),
        ),
    )
    for warning in found:
        assert not schema_errors("Warning", warning)
    return cast("list[dict[str, Any]]", found)


def test_a_version_states_the_projected_years_among_its_rows_and_every_run():
    manifest = _manifest(("partial", False, 2025, 2025), ("projected", True, 2026, 2033))

    [warning] = _cautions(manifest)
    facts = coverage_facts(manifest, series=1, judged=True, span=("2024", "2030"))

    assert warning["code"] == "years_not_final"
    assert warning["params"] == {"projected_years": [2026, 2027, 2028, 2029, 2030]}
    assert "2026 to 2030" in warning["detail"]
    assert facts["held_back"] == ["2025 (partial)", "2026 to 2033 (projected, served)"]
    assert facts["held_back_runs"] == [
        {
            "start_year": start,
            "end_year": end,
            "partial": partial,
            "served": not partial,
            "source": _SOURCE,
            "source_name": "World Bank IDS",
            **({"reported_share": _SHARE} if partial else {}),
        }
        for start, end, partial in ((2025, 2025, True), (2026, 2033, False))
    ]
    assert not schema_errors("Coverage", facts)


@pytest.mark.parametrize(
    ("runs", "params"),
    [
        ([("projected", False, 2026, 2033)], None),
        ([("projected", True, 2031, 2033)], None),
        (
            [("partial", True, 2024, 2024), ("projected", True, 2030, 2031)],
            {"partial_years": [2024], "projected_years": [2030]},
        ),
    ],
    ids=["left-out", "after-its-rows", "both-kinds"],
)
def test_only_the_served_years_among_the_rows_are_warned_of(runs, params):
    assert [each["params"] for each in _cautions(_manifest(*runs))] == ([params] if params else [])


def test_figures_at_a_projected_rate_are_warned_of_with_their_years():
    [warning] = _cautions(_manifest(), examples=["country/KEN@2025"], years=(2025, 2026))

    assert warning["code"] == "deflator_projected"
    assert warning["params"] == {
        "count": 2,
        "examples": ["country/KEN@2025"],
        "years": [2025, 2026],
    }
