"""Which places a sum may add up (`place_overlaps.PlaceOverlaps`), and what a derived build does
with two that share amounts."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import pyarrow as pa
import pytest

from dfo_analysis_engine.refusal import AnalysisRefused, Refusal, RefusalCode
from dfo_analysis_engine.run.amounts import refuse_shared
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.analysis.builds.build import InputUnreadable, StoredVersions
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.place_overlaps import PlaceOverlaps
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.doors.worker.step_refusals import step_refusal_detail
from dfo_apis.datasets.doors.worker.v2_jobs import _labels
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _canonical as canonical_definition,
)

# UNICEF's Middle East and North Africa, which no list declares.
_NO_LIST = "undata-geo/G00152000"
# The United Nations' least developed countries, which Bhutan left in 2023.
_LEAST_DEVELOPED = "undata-geo/G00404000"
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
    "WorldBankLowerMiddleIncome": (("WorldBankIncomeGroup",), ()),
    "WorldBankUpperMiddleIncome": (("WorldBankIncomeGroup",), ()),
    "WorldBankLowAndMiddleIncome": (("WorldBankIncomeGroup",), ()),
    "WorldBankHighIncome": (("WorldBankIncomeGroup",), ()),
    _NO_LIST: (("GeoRegion",), ("Earth",)),
    _ENGLAND: (("GeoRegion",), ("Earth",)),
    _ENGLAND_AND_WALES: (("GeoRegion",), ("Earth",)),
    "country/KEN": (_COUNTRY, ("EasternAfrica", "africa")),
    "country/NGA": (_COUNTRY, ("WesternAfrica", "africa")),
    "country/USA": (_COUNTRY, ("northamerica",)),
    "country/GBR": (_COUNTRY, ("NorthernEurope", "europe")),
    "geoId/06": (_STATE, ("country/USA",)),
    "geoId/48": (_STATE, ("country/USA",)),
    "wikidataId/Q62": (("City",), ("country/USA",)),
    "country/BTN": (_COUNTRY, ("SouthernAsia", "LeastDevelopedCountries", _LEAST_DEVELOPED)),
    "LeastDevelopedCountries": (("UNGeoRegion",), ()),
    _LEAST_DEVELOPED: (("UNGeoRegion",), ()),
    f"{_LEAST_DEVELOPED[:-3]}100": (("UNGeoRegion",), ()),
    f"{_LEAST_DEVELOPED[:-3]}300": (("UNGeoRegion",), ()),
    "country/MDV": (_COUNTRY, ("asia",)),
    "country/AFG": (_COUNTRY, ("asia",)),
    "country/VNM": (_COUNTRY, ("asia",)),
    "country/IDN": (_COUNTRY, ("asia",)),
    **dict.fromkeys(
        ("country/PAK", "country/LVA", "country/COL", "country/VEN", "country/KOR"), (_COUNTRY, ())
    ),
    **dict.fromkeys(
        (
            "WorldBankSouthAsia",
            "undata-geo/G00124200",
            "undata-geo/G00160200",
            "undata-geo/G00401000",
            "undata-geo/G00402000",
            "undata-geo/G00406200",
            "undata-geo/G00407200",
            "undata-geo/G00407500",
            "undata-geo/G00407700",
            "undata-geo/G00500540",
            "groups/WB.IncomeGroup.Low",
            "EuropeanUnion",
        ),
        (_REGION, ()),
    ),
    "WorldBankIDATotal": (("WorldBankLendingGroup",), ()),
    "undata-geo/G00121000": (("UNGeoRegion",), ()),
    "groups/OPEC": (("Organization",), ()),
    "country/AGO": (_COUNTRY, ("africa",)),
    "country/EST": (_COUNTRY, ("NorthernEurope", "europe")),
    "country/SUN": (_COUNTRY, ()),
    "country/DEU": (_COUNTRY, ("europe",)),
    "country/DDR": (_COUNTRY, ()),
    "country/SDN736": (_COUNTRY, ("africa",)),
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
        (("WorldBankLowIncome", "country/USA"), None),
        # Nigeria was a low income country until 2008, and lower middle income since.
        (
            ("WorldBankLowIncome", "country/NGA"),
            ("WorldBankLowIncome", "country/NGA", "country/NGA", "WorldBankLowIncome"),
        ),
        (("WorldBankLowIncome", "country/AFG"), ("WorldBankLowIncome", "country/AFG", ...)),
        # Estonia left upper middle income, and is in Northern Europe.
        (
            ("WorldBankUpperMiddleIncome", "NorthernEurope"),
            ("WorldBankUpperMiddleIncome", "NorthernEurope", ..., "WorldBankUpperMiddleIncome"),
        ),
        # Viet Nam left the International Development Association, and no source read states
        # every country that did.
        (
            ("WorldBankIDATotal", "country/VNM"),
            ("WorldBankIDATotal", "country/VNM", ..., "WorldBankIDATotal"),
        ),
        (("WorldBankIDATotal", "country/USA"), ("WorldBankIDATotal", "country/USA", None)),
        (("WorldBankLowIncome", "WorldBankLowerMiddleIncome"), None),
        (("WorldBankLowAndMiddleIncome", "WorldBankHighIncome"), None),
        (
            ("WorldBankLowAndMiddleIncome", "WorldBankLowIncome"),
            ("WorldBankLowAndMiddleIncome", "WorldBankLowIncome", "country/AFG"),
        ),
        (
            ("WorldBankUpperMiddleIncome", "country/SUN"),
            ("WorldBankUpperMiddleIncome", "country/SUN", ...),
        ),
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
        (
            ("groups/OPEC", "country/AGO"),
            ("groups/OPEC", "country/AGO", "country/AGO", "groups/OPEC"),
        ),
        (
            ("groups/OPEC", "country/IDN"),
            ("groups/OPEC", "country/IDN", "country/IDN", "groups/OPEC"),
        ),
        (("groups/OPEC", "country/USA"), None),
        (
            ("WorldBankSouthAsia", "country/PAK"),
            ("WorldBankSouthAsia", "country/PAK", "country/PAK", "WorldBankSouthAsia"),
        ),
        (
            ("undata-geo/G00124200", "country/IDN"),
            ("undata-geo/G00124200", "country/IDN", "country/IDN", "undata-geo/G00124200"),
        ),
        (
            ("undata-geo/G00407700", "country/IDN"),
            ("undata-geo/G00407700", "country/IDN", "country/IDN", "undata-geo/G00407700"),
        ),
        (
            ("undata-geo/G00407500", "country/LVA"),
            ("undata-geo/G00407500", "country/LVA", "country/LVA", "undata-geo/G00407500"),
        ),
        (
            ("undata-geo/G00407200", "country/COL"),
            ("undata-geo/G00407200", "country/COL", "country/COL", "undata-geo/G00407200"),
        ),
        (
            ("undata-geo/G00500540", "country/VEN"),
            ("undata-geo/G00500540", "country/VEN", "country/VEN", "undata-geo/G00500540"),
        ),
        (
            ("groups/WB.IncomeGroup.Low", "country/NGA"),
            (
                "groups/WB.IncomeGroup.Low",
                "country/NGA",
                "country/NGA",
                "groups/WB.IncomeGroup.Low",
            ),
        ),
        (
            ("undata-geo/G00401000", "country/KOR"),
            ("undata-geo/G00401000", "country/KOR", "country/KOR", "undata-geo/G00401000"),
        ),
        # A country is in one part of a division a year, whatever part it was in before.
        (("undata-geo/G00407500", "undata-geo/G00406200"), None),
        (("undata-geo/G00401000", "undata-geo/G00402000"), None),
        (("undata-geo/G00124200", "undata-geo/G00160200"), None),
        (("EuropeanUnion", "country/USA"), None),
        (("WorldBankSouthAsia", "country/KEN"), None),
        (("groups/OECD.DAC", "groups/OECD.NonDAC"), None),
        (("groups/WB.IncomeGroup.Low", "country/USA"), None),
        # No source states every country that was once in this one.
        (("undata-geo/G00401000", "country/KEN"), ("undata-geo/G00401000", "country/KEN", None)),
        (
            ("LeastDevelopedCountries", "country/BTN"),
            ("LeastDevelopedCountries", "country/BTN", "country/BTN"),
        ),
        (
            (_LEAST_DEVELOPED, "country/MDV"),
            (_LEAST_DEVELOPED, "country/MDV", "country/MDV", _LEAST_DEVELOPED),
        ),
        ((f"{_LEAST_DEVELOPED[:-3]}100", f"{_LEAST_DEVELOPED[:-3]}300"), None),
        ((f"{_LEAST_DEVELOPED[:-3]}100", "country/NGA"), None),
        ((f"{_LEAST_DEVELOPED[:-3]}100", "country/USA"), None),
        ((_LEAST_DEVELOPED, "country/BTN"), (_LEAST_DEVELOPED, "country/BTN", "country/BTN")),
        (
            ("undata-geo/G00121000", "country/SDN736"),
            ("country/SDN736", "undata-geo/G00121000", "country/SDN736"),
        ),
        (("country/SUN", "country/EST"), ("country/EST", "country/SUN", "country/EST")),
        (("country/DDR", "country/DEU"), ("country/DEU", "country/DDR", "country/DDR")),
        (("country/SDN736", "country/KEN"), ("country/SDN736", "country/KEN", None)),
        (("country/SDN736", "africa"), ("africa", "country/SDN736", "country/SDN736")),
        (("geoId/06", "wikidataId/Q62"), ("geoId/06", "wikidataId/Q62", None)),
        ((_NO_LIST,), None),
    ],
    ids=lambda case: "-".join(map(str, case)) if isinstance(case, tuple) else "apart",
)
def test_two_places_overlap_when_one_is_inside_the_other_or_both_share_a_country(places, overlap):
    found = next(PlaceOverlaps(enrichment=_enrichment())(places), None)

    if overlap is None:
        assert found is None
        return
    assert found is not None
    first, second, shared, *in_some_years = overlap
    assert found.in_some_years == (in_some_years[0] if in_some_years else None)
    assert found.places == (first, second)
    if shared is ...:
        assert found.shared is not None and found.shared.startswith("country/")
    else:
        assert found.shared == shared


def test_a_refusal_names_a_place_by_its_id_when_its_name_cannot_be_read():
    refused = AnalysisRefused(
        Refusal.places_overlap(
            places=("WorldBankLowIncome", "country/NGA"),
            shared="country/NGA",
            in_some_years="WorldBankLowIncome",
        )
    )

    def detail(reader: FakeMintGraphReader) -> str:
        deps = SimpleNamespace(enrichment=EnrichmentLookup(cast(Any, reader)), deadline=None)
        return step_refusal_detail(
            refused, {"steps": [_sum()]}, lines={}, labels=_labels(cast(Any, deps))
        )

    names = {"WorldBankLowIncome": "Low income", "country/NGA": "Nigeria"}
    named = FakeMintGraphReader(arcs={ref: {"name": (name,)} for ref, name in names.items()})
    assert "Low income may include Nigeria, which was in the group in some years" in detail(named)
    assert "Low income (WorldBankLowIncome) and Nigeria (country/NGA)" in detail(named)
    assert "WorldBankLowIncome may include country/NGA, which" in detail(_Unread())


class _Unread(FakeMintGraphReader):
    """A graph whose reads all fail."""

    def node_arcs_many(self, *args: Any, **kwargs: Any) -> Any:
        raise GraphReadError("the graph did not answer")


@pytest.mark.parametrize(
    ("inputs", "by", "compares"),
    [
        (("a", "a"), ["period"], False),
        (("a", "a"), [{"role": "sector", "level": 0}, "period"], True),
        (("a", "b"), ["period"], True),
    ],
    ids=["one-input", "one-input-at-two-levels", "two-inputs"],
)
def test_a_run_compares_the_amounts_of_two_roots(inputs, by, compares):
    first, second = inputs
    steps = [
        {**_sum(), "as": "x", "input": first, "by": by},
        _summed("y", second),
        _both("t", "x", "y"),
    ]
    source = _Places(
        store=cast(Any, None), reads={}, enrichment=_enrichment(), held={}, groupby_index=None
    )

    reading = source.reading({"inputs": dict.fromkeys(inputs, _dataset("a")), "steps": steps})

    assert reading.compares is compares


def test_an_input_computed_again_is_priced_beside_those_already_held():
    derived = {"c": ("a", _KENYA_SUM), "d": ("a", _NIGERIA_SUM)}

    def computed(*names: str) -> tuple[list[int], _Places]:
        source = _Places(
            store=cast(Any, None),
            reads={},
            enrichment=_enrichment(),
            groupby_index=current_release().views.code_index,
            held={_dataset("a"): _THREE},
            derived={
                _dataset(name): (_dataset(origin), steps)
                for name, (origin, steps) in derived.items()
            },
        )
        prices: list[int] = []

        def permit(price: Price) -> Any:
            prices.append(price.bytes)
            return nullcontext()

        versions = {
            name: InputVersion(dataset_id=_dataset(name), version_id="cv_" + name * 32)
            for name in names
        }
        source.read_inputs_again({"steps": [_sum()]}, versions, permit=permit)
        return prices, source

    [alone], _ = computed("d")
    [_, after], both = computed("c", "d")

    kept = both.computed_again["cv_" + "c" * 32]
    assert kept is not None and kept.amounts is not None and kept.amounts.cells is not None
    assert after - alone == kept.frame.table.nbytes + kept.amounts.cells.nbytes > 0


def test_two_totals_say_a_member_was_in_one_of_them_only_in_some_years():
    steps = [
        _only("l", "WorldBankLowIncome"),
        _summed("ls", "l"),
        *_NIGERIA_SUM,
        _both("t", "ls", "ns"),
    ]
    rows = _in("2020", ("WorldBankLowIncome", 5.0), _NIGERIA)

    with pytest.raises(AnalysisRefused) as refused:
        _built(rows, steps=steps, lines=_BY_PLACE)

    detail = step_refusal_detail(refused.value, {"steps": steps}, lines={"a": _BY_PLACE})
    assert "WorldBankLowIncome may include country/NGA, which was in the group" in detail


def test_a_containing_place_with_no_id_is_a_failed_read():
    arcs = {
        ref: {"typeOf": ("GeoRegion",), "containedInPlace": (UNRESOLVED_NODE,)}
        for ref in (_NO_LIST, "geoId/06")
    }
    enrichment = EnrichmentLookup(cast(Any, FakeMintGraphReader(arcs=arcs)))

    with pytest.raises(GraphReadError):
        next(PlaceOverlaps(enrichment=enrichment)((_NO_LIST, "geoId/06")), None)


_BY_PLACE = Lines(keys=frozenset({"place"}), base=True)
type _Row = tuple[str, str, float]
_KENYA, _NIGERIA, _WORLD = ("country/KEN", 3.0), ("country/NGA", 4.0), ("Earth", 100.0)


def _in(year: str, *places: tuple[str, float]) -> list[_Row]:
    return [(place, year, value) for place, value in places]


@dataclass(kw_only=True)
class _Places(StoredVersions):
    """`StoredVersions` over `held`, the rows of each dataset's one version, each dataset's of
    one variable. `derived` gives the steps of a version computed from another dataset, whose
    rows are the ones those steps give, or None for one whose definition is gone."""

    held: dict[str, list[_Row]]
    variables: dict[str, str] = field(default_factory=dict)
    derived: dict[str, tuple[str, list[dict[str, Any]] | None]] = field(default_factory=dict)

    def version(self, version_id: str) -> Any:
        if version_id not in self.versions:
            self.versions[version_id] = self._row(version_id)
        return self.versions[version_id]

    def recorded_definition(self, version: Any, versions: Any) -> Any:
        source, steps = self.derived[version.dataset_id]
        if steps is None:
            raise InputUnreadable("gone")
        definition = canonical_definition(
            {"identity_version": 2, "inputs": {"a": source}, "steps": steps}
        )
        return definition, {"a": _BY_PLACE}

    def _row(self, version_id: str) -> Any:
        dataset_id = version_id.replace("cv_", "spec_")
        source, _ = self.derived.get(dataset_id, (None, None))
        return SimpleNamespace(
            dataset_id=dataset_id,
            version_id=version_id,
            inputs={} if source is None else {"a": source.replace("spec_", "cv_")},
            resolved_periods=None,
        )

    def rows(self, version: Any) -> int:
        return len(self.held.get(version.dataset_id, ()))

    def root_frame(self, version: Any, *, groupby: Any) -> Any:
        if version.dataset_id in self.derived:
            source, steps = self.derived[version.dataset_id]
            return self.computed(source, steps or _NIGERIA_SUM)
        variable = self.variables.get(version.dataset_id, "dcid:SV")
        return frame_of_rows(
            ("stat_var", "observationAbout", "time_period", "value", "unit"),
            [(variable, *row, "USD") for row in self.held[version.dataset_id]],
        )

    def computed(self, source: str, steps: list[dict[str, Any]]) -> Any:
        """The frame `steps` give over the dataset `source`."""
        version = InputVersion(dataset_id=source, version_id=source.replace("spec_", "cv_"))
        definition = canonical_definition(
            {"identity_version": 2, "inputs": {"a": source}, "steps": steps}
        )
        request = derived_request(definition, versions={"a": version}, lines={"a": _BY_PLACE})
        return compute_analysis(
            request, source=self.reading(definition), memberships=self.memberships
        ).evaluation.frame


def _dataset(name: str) -> str:
    return "spec_" + name * 32


def _built(
    *inputs: list[_Row],
    steps: list[dict[str, Any]],
    lines: Lines,
    variables: dict[str, str] | None = None,
    derived: dict[str, tuple[str, list[dict[str, Any]] | None]] | None = None,
) -> list[float]:
    """The values `steps` give over `inputs`, named `a` and `b` and each with `lines`, as a
    derived build computes them. `derived` names inputs computed from another by steps, each
    with one line, and `variables` gives an input's variable."""
    held = dict(zip("ab", inputs, strict=False))
    computed = derived or {}
    read = {step[side] for step in steps for side in ("input", "of") if side in step}
    versions = {
        name: InputVersion(dataset_id=_dataset(name), version_id="cv_" + name * 32)
        for name in sorted(read & {*held, *computed})
    }
    definition = canonical_definition(
        {
            "identity_version": 2,
            "inputs": {name: version.dataset_id for name, version in versions.items()},
            "steps": steps,
        }
    )
    one_line = Lines(keys=frozenset())
    request = derived_request(
        definition,
        versions=versions,
        lines={name: one_line if name in computed else lines for name in versions},
    )
    source = _Places(
        store=cast(Any, None),
        reads={},
        enrichment=_enrichment(),
        groupby_index=current_release().views.code_index,
        held={_dataset(name): rows for name, rows in held.items()},
        variables={_dataset(name): variable for name, variable in (variables or {}).items()},
        derived={
            _dataset(name): (_dataset(origin), their_steps)
            for name, (origin, their_steps) in computed.items()
        },
    ).reading(definition)
    source.read_inputs_again(definition, versions)
    result = compute_analysis(request, source=source, memberships=source.memberships)
    return sorted(row["value"] for row in result.evaluation.frame.table.to_pylist())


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
            (f"the members of {_NO_LIST} are not all known",),
        ),
        (
            _in("2020", ("WorldBankLowIncome", 5.0), _NIGERIA),
            [_sum()],
            (
                "WorldBankLowIncome may include country/NGA, which was in the group in some years",
                "keeps one of the two, or keep place in",
            ),
        ),
        (
            _in("2020", ("WorldBankLowIncome", 5.0), ("country/AFG", 4.0)),
            [_sum()],
            ("WorldBankLowIncome includes country/AFG, so amounts would count twice",),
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
    ids=[
        "sum",
        "mean",
        "regions-that-share-a-country",
        "no-list",
        "a-past-member",
        "a-member",
        "the-side-a-share-divides-by",
    ],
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


def _summed(name: str, source: str, *by: str, operation: str = "sum") -> dict[str, Any]:
    return {**_sum(*by, operation=operation), "as": name, "input": source}


def _both(name: str, one: str, other: str, operation: str = "sum") -> dict[str, Any]:
    return {"as": name, "op": "compare", "input": one, "of": other, "operation": operation}


def _share(name: str, one: str, other: str) -> dict[str, Any]:
    return {
        "as": name,
        "op": "share",
        "operation": "share",
        "input": one,
        "of": other,
        "match": "pooled",
    }


_KENYA_SUM = [_only("k", "country/KEN"), _summed("ks", "k")]
_NIGERIA_SUM = [_only("n", "country/NGA"), _summed("ns", "n")]
_WORLD_SUM = [_only("w", "Earth"), _summed("ws", "w")]
_THREE = _in("2020", _KENYA, _NIGERIA, _WORLD)


@pytest.mark.parametrize(
    ("rows", "steps", "named"),
    [
        (_THREE, [*_KENYA_SUM, *_WORLD_SUM, _both("t", "ks", "ws")], "Earth includes country/KEN"),
        (
            _THREE,
            [
                {
                    **_only("k", "country/KEN"),
                    "where": {"column": "place", "in": ["country/KEN", "country/NGA"]},
                },
                _summed("ks", "k"),
                *_WORLD_SUM,
                _both("t", "ks", "ws"),
            ],
            "Earth includes country/KEN",
        ),
        (
            _THREE,
            [*_KENYA_SUM, _only("w", "Earth"), _both("t", "ks", "w")],
            "Earth includes country/KEN",
        ),
        (
            _THREE,
            [*_KENYA_SUM, *_WORLD_SUM, _both("two", "ks", "ks"), _both("t", "two", "ws")],
            "Earth includes country/KEN",
        ),
        (
            _in("2019", _NIGERIA) + _in("2020", _KENYA) + _in("2019", _WORLD) + _in("2020", _WORLD),
            [
                {
                    **_only("k", "country/KEN"),
                    "where": {"column": "place", "in": ["country/KEN", "country/NGA"]},
                },
                _summed("ks", "k"),
                *_WORLD_SUM,
                _both("t", "ks", "ws"),
            ],
            "for 20",
        ),
        (
            _THREE,
            [
                *_KENYA_SUM,
                *_NIGERIA_SUM,
                _both("kn", "ks", "ns"),
                _both("t", "kn", "ks"),
            ],
            "both include country/KEN",
        ),
        (
            _THREE,
            [
                *_KENYA_SUM,
                *_WORLD_SUM,
                _share("kw", "ks", "ws"),
                _share("ww", "ws", "ws"),
                _both("t", "kw", "ww"),
            ],
            "Earth includes country/KEN",
        ),
    ],
    ids=[
        "two-sums",
        "two-countries-and-the-world",
        "a-sum-and-an-input",
        "a-figure-twice-then-the-world",
        "another-country-each-year",
        "a-country-in-both-sums",
        "two-shares",
    ],
)
def test_a_step_refuses_values_that_share_amounts_no_column_names(rows, steps, named):
    with pytest.raises(AnalysisRefused) as refused:
        _built(rows, steps=steps, lines=_BY_PLACE)

    assert refused.value.code is RefusalCode.PLACE_LEVELS_MIXED
    detail = step_refusal_detail(refused.value, {"steps": steps}, lines={"a": _BY_PLACE})
    assert named in detail
    assert "filter step" not in detail


@pytest.mark.parametrize(
    ("steps", "values"),
    [
        ([*_KENYA_SUM, *_NIGERIA_SUM, _both("t", "ks", "ns")], [7]),
        ([*_KENYA_SUM, _both("t", "ks", "ks")], [6]),
        (
            [
                *_KENYA_SUM,
                *_WORLD_SUM,
                _both("rest", "ws", "ks", "difference"),
                _both("t", "rest", "ks"),
            ],
            [100],
        ),
    ],
    ids=["countries-apart", "a-figure-twice", "the-rest-and-its-part"],
)
def test_a_step_adds_values_that_share_no_amount(steps, values):
    assert _built(_THREE, steps=steps, lines=_BY_PLACE) == pytest.approx(values)


def test_figures_of_two_variables_share_no_amount():
    pair = [_summed("m", "a"), _summed("f", "b"), _both("t", "m", "f")]
    male, female = _in("2020", _KENYA, _NIGERIA), _in("2020", _KENYA, ("country/USA", 5.0))

    built = _built(
        male,
        female,
        steps=pair,
        lines=_BY_PLACE,
        variables={"a": "dcid:Male", "b": "dcid:Female"},
    )
    assert built == [15]
    with pytest.raises(AnalysisRefused):
        _built(male, female, steps=pair, lines=_BY_PLACE)


def test_a_sum_of_stored_results_reads_what_each_adds_up():
    kenya, nigeria, world = (("a", steps) for steps in (_KENYA_SUM, _NIGERIA_SUM, _WORLD_SUM))
    step = [_both("t", "c", "d")]

    apart = _built(_THREE, steps=step, lines=_BY_PLACE, derived={"c": kenya, "d": nigeria})
    assert apart == [7]
    for other, words in (
        ({"d": world}, "Earth includes country/KEN"),
        ({"d": ("a", None)}, "what they add up is not known"),
    ):
        with pytest.raises(AnalysisRefused) as refused:
            _built(_THREE, steps=step, lines=_BY_PLACE, derived={"c": kenya, **other})
        detail = step_refusal_detail(
            refused.value, {"steps": step}, lines={"c": _BY_PLACE, "d": _BY_PLACE}
        )
        assert words in detail


_REST = [*_WORLD_SUM, *_KENYA_SUM, _both("rest", "ws", "ks", "difference")]


@pytest.mark.parametrize(
    ("steps", "named"),
    [
        ([*_REST, *_NIGERIA_SUM, _both("t", "rest", "ns")], ("Earth", "country/NGA")),
        ([*_REST, _both("t", "rest", "ws")], ("Earth", "Earth")),
        (
            [
                *_REST,
                *_NIGERIA_SUM,
                _both("other", "ws", "ns", "difference"),
                _both("t", "rest", "other"),
            ],
            ("Earth", "Earth"),
        ),
        (
            [*_REST, _both("back", "rest", "ks"), _both("t", "back", "ks")],
            ("Earth", "country/KEN"),
        ),
        (
            [
                *_WORLD_SUM,
                *_KENYA_SUM,
                *_NIGERIA_SUM,
                _summed("top", "a", operation="max"),
                _both("less", "ws", "top", "difference"),
                _both("t", "less", "ks"),
            ],
            ("Earth", "country/KEN"),
        ),
    ],
    ids=["a-part-left-in", "the-whole", "two-rests", "its-part-twice", "less-a-maximum"],
)
def test_a_sum_adds_back_to_a_difference_only_what_it_took_away(steps, named):
    with pytest.raises(AnalysisRefused) as refused:
        _built(_THREE, steps=steps, lines=_BY_PLACE)

    assert refused.value.refusal.fix["amounts_of"] == list(named)
    detail = step_refusal_detail(refused.value, {"steps": steps}, lines={"a": _BY_PLACE})
    assert detail.startswith("The step t would add up two values")


@pytest.mark.parametrize(
    ("steps", "values"),
    [
        ([*_KENYA_SUM, _both("t", "c", "ks")], [100]),
        ([*_NIGERIA_SUM, _both("t", "c", "ns")], None),
    ],
    ids=["the-part-taken-away", "another-part"],
)
def test_a_stored_difference_states_what_it_took_away(steps, values):
    derived = {"c": ("a", _REST)}

    if values is not None:
        assert _built(_THREE, steps=steps, lines=_BY_PLACE, derived=derived) == values
        return
    with pytest.raises(AnalysisRefused) as refused:
        _built(_THREE, steps=steps, lines=_BY_PLACE, derived=derived)
    assert refused.value.refusal.fix["amounts_of"] == ["Earth", "country/NGA"]


def test_the_growth_taken_away_is_added_back():
    rows = _in("2019", ("country/KEN", 2.0), ("Earth", 90.0)) + _in("2020", _KENYA, _WORLD)
    grown = {"op": "growth", "operation": "difference", "period": {"from": 2019, "to": 2020}}
    steps = [
        _only("k", "country/KEN"),
        {**grown, "as": "kg", "input": "k"},
        _summed("ks", "kg"),
        _only("w", "Earth"),
        {**grown, "as": "wg", "input": "w"},
        _summed("ws", "wg"),
        _both("rest", "ws", "ks", "difference"),
        _both("t", "rest", "ks"),
    ]

    assert _built(rows, steps=steps, lines=_BY_PLACE) == [10]


def test_a_growth_taken_away_does_not_make_room_for_its_place():
    """World less Kenya's growth still counts Kenya, so Kenya is not added back to it."""
    spans = _in("2019/2020", ("country/KEN", 5.0), _WORLD)
    years = _in("2019", ("country/KEN", 2.0)) + _in("2020", _KENYA)
    steps = [
        *_WORLD_SUM,
        {
            "as": "g",
            "op": "growth",
            "input": "b",
            "operation": "difference",
            "period": {"from": 2019, "to": 2020},
        },
        _summed("gs", "g"),
        _both("less", "ws", "gs", "difference"),
        *_KENYA_SUM,
        _both("t", "less", "ks"),
    ]

    with pytest.raises(AnalysisRefused) as refused:
        _built(spans, years, steps=steps, lines=_BY_PLACE, variables=dict.fromkeys("ab", "dcid:SV"))

    assert refused.value.refusal.fix["amounts_of"] == ["Earth", "country/KEN"]


def test_two_differences_that_take_one_amount_away_twice_are_not_added():
    steps = [
        _both("x", "a", "b", "difference"),
        {"as": "xw", "op": "filter", "input": "x", "where": {"column": "place", "in": ["Earth"]}},
        _summed("w", "xw"),
        {
            "as": "xk",
            "op": "filter",
            "input": "x",
            "where": {"column": "place", "in": ["country/KEN"]},
        },
        _summed("k", "xk"),
        _both("t", "w", "k"),
    ]
    other = _in("2020", ("country/KEN", 1.0), ("Earth", 10.0))

    with pytest.raises(AnalysisRefused) as refused:
        _built(_THREE, other, steps=steps, lines=_BY_PLACE, variables={"b": "dcid:Other"})

    assert refused.value.refusal.fix["amounts_of"] == ["Earth", "country/KEN"]


@pytest.mark.parametrize(
    ("steps", "name"),
    [
        (
            [
                _only("k", "country/KEN"),
                _summed("one", "k"),
                _summed("two", "a"),
                _both("t", "one", "two"),
            ],
            "two",
        ),
        (
            [
                _summed("one", "a"),
                _only("k", "country/KEN"),
                _summed("two", "k"),
                _both("t", "two", "one"),
            ],
            "one",
        ),
        ([*_KENYA_SUM, *_WORLD_SUM, _both("first", "ks", "ks"), _both("t", "ws", "first")], "t"),
        (
            [*_KENYA_SUM, *_WORLD_SUM, _both("first", "ks", "ws"), _both("t", "first", "ks")],
            "first",
        ),
    ],
    ids=["the-second-side", "a-side-stated-first", "the-last-of-two-sums", "a-sum-under-a-sum"],
)
def test_a_refusal_names_its_step_where_another_runs_the_same_verb(steps, name):
    with pytest.raises(AnalysisRefused) as refused:
        _built(_THREE, steps=steps, lines=_BY_PLACE)

    detail = step_refusal_detail(refused.value, {"steps": steps}, lines={"a": _BY_PLACE})
    assert detail.startswith(f"The step {name} would add up")


def _amounts_of(place: str, side: int, reporter: str | None) -> dict[str, Any]:
    return {
        "amounts.cell": 0,
        "amounts.side": side,
        "stat_var": "dcid:SV",
        "observationAbout": place,
        "time_period": "2020",
        "reporting_organisation": reporter,
    }


@pytest.mark.parametrize(
    ("reporters", "refuses"),
    [
        ((None, "org/A"), True),
        (("org/A", None), True),
        (("org/A", "org/A"), True),
        ((None, None), True),
        (("org/A", "org/B"), False),
    ],
)
def test_an_amount_that_names_no_reporter_may_be_any_reporters(reporters, refuses):
    held = _Places(
        store=cast(Any, None), reads={}, enrichment=_enrichment(), held={}, groupby_index=None
    )
    cells = pa.Table.from_pylist(
        [
            _amounts_of("country/KEN", 0, reporters[0]),
            _amounts_of("Earth", 1, reporters[1]),
        ]
    )

    if not refuses:
        refuse_shared(cells, memberships=held.memberships)
        return
    with pytest.raises(AnalysisRefused) as refused:
        refuse_shared(cells, memberships=held.memberships)
    assert refused.value.refusal.fix["amounts_of"] == ["Earth", "country/KEN"]


def test_a_stored_result_beside_the_dataset_it_was_made_from_counts_an_amount_once():
    steps = [_only("w", "Earth"), _both("t", "c", "w")]

    with pytest.raises(AnalysisRefused) as refused:
        _built(_THREE, steps=steps, lines=_BY_PLACE, derived={"c": ("a", _KENYA_SUM)})
    assert refused.value.refusal.fix["amounts_of"] == ["Earth", "country/KEN"]
