"""Which places a sum may add up (`place_overlaps.PlaceOverlaps`), and what a derived build does
with two that share amounts."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_analysis_engine.kernel.memberships import PlaceOverlap
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_apis.datasets.analysis.builds.build import StoredVersions
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.place_overlaps import PlaceOverlaps
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.doors.worker.step_refusals import step_refusal_detail
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _canonical as canonical_definition,
)

# UNICEF's Middle East and North Africa, which no list declares.
_NO_LIST = "undata-geo/G00152000"
_ENGLAND, _ENGLAND_AND_WALES = "undata-geo/G00000920", "undata-geo/G00000930"

_COUNTRY = ("Country",)
_REGION = ("UNGeoRegion",)
_STATE = ("AdministrativeArea1",)
_TYPES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "Earth": (("Place",), ()),
    "africa": (("Continent",), ("Earth",)),
    "europe": (("Continent",), ("Earth",)),
    "EasternAfrica": (_REGION, ("africa", "Earth")),
    "WesternAfrica": (_REGION, ("africa", "Earth")),
    "NorthernEurope": (_REGION, ("europe", "Earth")),
    "WorldBankLowIncome": (("WorldBankIncomeGroup",), ()),
    _NO_LIST: (("GeoRegion",), ("Earth",)),
    _ENGLAND: (("GeoRegion",), ("Earth",)),
    _ENGLAND_AND_WALES: (("GeoRegion",), ("Earth",)),
    "country/KEN": (_COUNTRY, ("EasternAfrica", "africa")),
    "country/NGA": (_COUNTRY, ("WesternAfrica", "africa")),
    "country/USA": (_COUNTRY, ("northamerica",)),
    "country/GBR": (_COUNTRY, ("NorthernEurope", "europe")),
    "geoId/06": (_STATE, ("country/USA",)),
    "geoId/48": (_STATE, ("country/USA",)),
    "geoId/06037": (("AdministrativeArea2",), ("geoId/06",)),
}


def _enrichment() -> EnrichmentLookup:
    return EnrichmentLookup(
        cast(
            Any,
            FakeMintGraphReader(
                arcs={
                    ref: {"typeOf": types, "containedInPlace": containers}
                    for ref, (types, containers) in _TYPES.items()
                }
            ),
        )
    )


@pytest.mark.parametrize(
    ("places", "overlap"),
    [
        (("country/KEN", "country/NGA"), None),
        (("country/KEN", "Earth"), ("Earth", "country/KEN", "country/KEN")),
        (("country/KEN", "africa"), ("africa", "country/KEN", "country/KEN")),
        (("africa", "europe"), None),
        (("WesternAfrica", "NorthernEurope"), None),
        (("EasternAfrica", "africa"), ("EasternAfrica", "africa", "country/ATF")),
        (("WorldBankLowIncome", "country/NGA"), None),
        (("EasternAfrica", "WorldBankLowIncome"), ("EasternAfrica", "WorldBankLowIncome", ...)),
        (("geoId/06", "geoId/48"), None),
        (("geoId/06", "country/KEN"), None),
        (("geoId/06037", "country/USA"), ("country/USA", "geoId/06037", "geoId/06037")),
        (("geoId/06037", "geoId/06"), ("geoId/06", "geoId/06037", "geoId/06037")),
        ((_ENGLAND, "country/GBR"), ("country/GBR", _ENGLAND, _ENGLAND)),
        ((_ENGLAND, "europe"), ("europe", _ENGLAND, _ENGLAND)),
        ((_ENGLAND, _ENGLAND_AND_WALES), (_ENGLAND_AND_WALES, _ENGLAND, _ENGLAND)),
        ((_ENGLAND, "country/KEN"), None),
        ((_NO_LIST, "country/KEN"), (_NO_LIST, "country/KEN", None)),
        ((_NO_LIST, "Earth"), ("Earth", _NO_LIST, _NO_LIST)),
        ((_NO_LIST,), None),
    ],
    ids=lambda case: "-".join(map(str, case)) if isinstance(case, tuple) else "apart",
)
def test_two_places_overlap_when_one_is_inside_the_other_or_both_share_a_country(places, overlap):
    found = PlaceOverlaps(enrichment=_enrichment())(places)

    if overlap is None:
        assert found is None
        return
    assert found is not None
    first, second, shared = overlap
    assert found.places == (first, second)
    if shared is ...:
        assert found.shared is not None and found.shared.startswith("country/")
    else:
        assert found == PlaceOverlap(places=(first, second), shared=shared)


_BY_PLACE = Lines(keys=frozenset({"place"}), base=True)
type _Row = tuple[str, str, float]
_KENYA, _NIGERIA, _WORLD = ("country/KEN", 3.0), ("country/NGA", 4.0), ("Earth", 100.0)


def _in(year: str, *places: tuple[str, float]) -> list[_Row]:
    return [(place, year, value) for place, value in places]


@dataclass(kw_only=True)
class _Places(StoredVersions):
    """`StoredVersions` over `held`, the rows of each dataset's one version."""

    held: dict[str, list[_Row]]

    def version(self, version_id: str) -> Any:
        return SimpleNamespace(dataset_id=version_id.replace("cv_", "spec_"), version_id=version_id)

    def rows(self, version: Any) -> int:
        return len(self.held[version.dataset_id])

    def root_frame(self, version: Any, *, groupby: Any) -> Any:
        return frame_of_rows(
            ("stat_var", "observationAbout", "time_period", "value", "unit"),
            [("dcid:SV", *row, "USD") for row in self.held[version.dataset_id]],
        )


def _built(*inputs: list[_Row], steps: list[dict[str, Any]], lines: Lines) -> list[float]:
    """The values `steps` give over `inputs`, named `a` and `b` and each with `lines`, as a
    derived build computes them."""
    named = dict(zip("ab", inputs, strict=False))
    versions = {
        name: InputVersion(dataset_id="spec_" + name * 32, version_id="cv_" + name * 32)
        for name in named
    }
    definition = canonical_definition(
        {
            "identity_version": 2,
            "inputs": {name: version.dataset_id for name, version in versions.items()},
            "steps": steps,
        }
    )
    request = derived_request(definition, versions=versions, lines=dict.fromkeys(named, lines))
    source = _Places(
        store=cast(Any, None),
        reads={},
        enrichment=_enrichment(),
        groupby_index=current_release().views.code_index,
        held={versions[name].dataset_id: rows for name, rows in named.items()},
    ).reading(definition)
    computed = compute_analysis(request, source=source, memberships=source.memberships)
    return sorted(row["value"] for row in computed.evaluation.frame.table.to_pylist())


def _sum(*by: str, operation: str = "sum") -> dict[str, Any]:
    return {
        "as": "t",
        "op": "aggregate",
        "input": "a",
        "by": [*by, "period"],
        "operation": operation,
    }


def _only(name: str, place: str) -> dict[str, Any]:
    return {"as": name, "op": "filter", "input": "a", "where": {"column": "place", "in": [place]}}


@pytest.mark.parametrize(
    ("rows", "steps", "values"),
    [
        (_in("2020", _KENYA, _NIGERIA), [_sum()], [7]),
        (_in("2019", _WORLD) + _in("2020", _WORLD), [_sum()], [100, 100]),
        (_in("2019", _WORLD) + _in("2020", _KENYA, _NIGERIA), [_sum()], [7, 100]),
        (_in("2020", _KENYA, _WORLD), [_sum("place")], [3, 100]),
        (_in("2020", _KENYA, _WORLD), [_sum(operation="max")], [100]),
        (
            _in("2020", ("WesternAfrica", 5.0), ("EasternAfrica", 6.0)),
            [_sum()],
            [11],
        ),
    ],
    ids=[
        "countries",
        "one-place-over-years",
        "world-in-a-year-of-its-own",
        "a-sum-that-keeps-the-place",
        "a-maximum",
        "regions-apart",
    ],
)
def test_a_step_adds_up_places_that_share_nothing(rows, steps, values):
    assert _built(rows, steps=steps, lines=_BY_PLACE) == pytest.approx(values)


@pytest.mark.parametrize(
    ("rows", "steps", "named"),
    [
        (_in("2020", _KENYA, _WORLD), [_sum()], ("Earth includes country/KEN",)),
        (_in("2020", _KENYA, _WORLD), [_sum(operation="mean")], ("Earth", "country/KEN")),
        (
            _in("2020", ("EasternAfrica", 5.0), ("WorldBankLowIncome", 6.0)),
            [_sum()],
            ("both include country/",),
        ),
        (
            _in("2020", (_NO_LIST, 5.0), _KENYA),
            [_sum()],
            (f"the members of {_NO_LIST} are not known",),
        ),
        (
            _in("2020", _KENYA, _WORLD),
            [
                _only("k", "country/KEN"),
                {
                    "as": "s",
                    "op": "share",
                    "operation": "share",
                    "input": "k",
                    "of": "a",
                    "match": "pooled",
                },
            ],
            ("Earth includes country/KEN",),
        ),
    ],
    ids=["sum", "mean", "regions-that-share-a-country", "no-list", "the-side-a-share-divides-by"],
)
def test_a_step_refuses_to_add_up_places_that_share_amounts(rows, steps, named):
    with pytest.raises(AnalysisRefused) as refused:
        _built(rows, steps=steps, lines=_BY_PLACE)

    assert refused.value.code is RefusalCode.PLACE_LEVELS_MIXED
    detail = step_refusal_detail(
        refused.value,
        {"steps": steps},
        lines={"a": _BY_PLACE},
    )
    assert detail.startswith(f"The step {steps[-1]['as']} would add up")
    assert "filter step on place" in detail
    for words in named:
        assert words in detail


def test_a_compare_adds_one_place_of_each_input_only_when_they_share_nothing():
    step = {"as": "both", "op": "compare", "input": "a", "of": "b", "operation": "sum"}
    one_place = Lines(keys=frozenset(), base=True)
    kenya = _in("2020", _KENYA)

    assert _built(kenya, _in("2020", _NIGERIA), steps=[step], lines=one_place) == [7]
    with pytest.raises(AnalysisRefused) as refused:
        _built(kenya, _in("2020", _WORLD), steps=[step], lines=one_place)
    assert refused.value.refusal.fix["shared_member"] == "country/KEN"
    less = {**step, "operation": "difference"}
    assert _built(kenya, _in("2020", _WORLD), steps=[less], lines=one_place) == [-97]
