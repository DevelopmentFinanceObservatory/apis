"""Which places a sum may add up (`place_overlaps.PlaceOverlaps`), and what a derived build does
with two that share amounts."""

from __future__ import annotations

import tracemalloc
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, cast

import pyarrow as pa
import pytest

from dfo_analysis_engine.kernel.memberships import Memberships
from dfo_analysis_engine.kernel.party_totals import PartyCells
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal, RefusalCode
from dfo_analysis_engine.run.amounts import refuse_shared
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.analysis.builds import build
from dfo_apis.datasets.analysis.builds.build import InputUnreadable, StoredVersions
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.place_overlaps import PlaceOverlaps
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.doors.worker.step_refusals import step_refusal_detail
from dfo_apis.datasets.doors.worker.v2_jobs import _labels
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.entity_resolution.pack.place_members import place_members
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _canonical as canonical_definition,
)

# UNICEF's Middle East and North Africa, which no list declares.
_DAC_EAST = "groups/OECD.DAC.Region.EasternAfrica"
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
        (("groups/OECD.DAC", "country/KEN"), None),
        (("groups/OECD.NonDAC", "country/KEN"), None),
        # A member of the DAC may have been a donor outside it before it joined.
        (("groups/OECD.NonDAC", "country/POL"), ("groups/OECD.NonDAC", "country/POL", None)),
        (
            ("groups/OECD.NonDAC", "country/KOR"),
            ("groups/OECD.NonDAC", "country/KOR", "country/KOR", "groups/OECD.NonDAC"),
        ),
        # Eastern Africa lies within South of Sahara, which India was never in.
        ((_DAC_EAST, "country/IND"), None),
        ((_DAC_EAST, "WorldBankSouthAsia"), None),
        ((_DAC_EAST, "country/NGA"), (_DAC_EAST, "country/NGA", None)),
        ((_DAC_EAST, "geoId/06"), (_DAC_EAST, "geoId/06", None)),
        (
            (_DAC_EAST, "groups/UN.SIDS"),
            (_DAC_EAST, "groups/UN.SIDS", ...),
        ),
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
        (("country/YUG", "country/KEN"), None),
        (("country/YUG", "country/HRV"), ("country/HRV", "country/YUG", "country/HRV")),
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


_AFRICA_SUM = [_only("e", "EasternAfrica"), _summed("es", "e")]
_SUMS = [*_WORLD_SUM, *_KENYA_SUM, *_NIGERIA_SUM, *_AFRICA_SUM]
_FOUR = [*_THREE, *_in("2020", ("EasternAfrica", 6.0))]


def _less(name: str, one: str, other: str) -> dict[str, Any]:
    return _both(name, one, other, "difference")


def _plus(name: str, one: str, other: str) -> dict[str, Any]:
    return _both(name, one, other)


_REST = [*_WORLD_SUM, *_KENYA_SUM, _less("rest", "ws", "ks")]
_TOPS = [
    _only("k", "country/KEN"),
    _only("n", "country/NGA"),
    _only("w", "Earth"),
    *(_summed(f"{name}s", name, operation="max") for name in "knw"),
]
_KENYA_AND_NIGERIA = {
    "as": "kn",
    "op": "filter",
    "input": "a",
    "where": {"column": "place", "in": ["country/KEN", "country/NGA"]},
}
_WORLD_AND_KENYA = ("Earth", "country/KEN")
_WORLD_AND_NIGERIA = ("Earth", "country/NGA")
_TWICE_WORLD = ("Earth", "Earth")


# World is 100, Kenya 3, Nigeria 4 and Eastern Africa 6. A case gives the figure the last step
# has, or the two places its refusal names.
@pytest.mark.parametrize(
    ("steps", "outcome"),
    [
        pytest.param([_plus("t", "ks", "ns")], 7, id="K+N"),
        pytest.param([_plus("t", "ks", "ks")], 6, id="K+K"),
        pytest.param([_less("t", "ws", "ks")], 97, id="W-K"),
        pytest.param([_plus("t", "ks", "ws")], _WORLD_AND_KENYA, id="K+W"),
        pytest.param([_plus("t", "ks", "w")], _WORLD_AND_KENYA, id="K+W-as-read"),
        pytest.param(
            [_KENYA_AND_NIGERIA, _summed("kns", "kn"), _plus("t", "kns", "ws")],
            _WORLD_AND_KENYA,
            id="sum-of-K-N+W",
        ),
        pytest.param([_less("r", "ws", "ks"), _plus("t", "r", "ks")], 100, id="(W-K)+K"),
        pytest.param(
            [_less("r", "ws", "ks"), _plus("t", "r", "ns")], _WORLD_AND_NIGERIA, id="(W-K)+N"
        ),
        pytest.param(
            [_less("r", "ks", "ns"), _less("t", "ws", "r")], _WORLD_AND_NIGERIA, id="W-(K-N)"
        ),
        pytest.param([_less("r", "ws", "ks"), _less("t", "ws", "r")], 3, id="W-(W-K)"),
        pytest.param(
            [_less("r", "ws", "ks"), _plus("two", "ks", "ks"), _plus("t", "r", "two")],
            _WORLD_AND_KENYA,
            id="(W-K)+(K+K)",
        ),
        pytest.param(
            [_less("r", "ws", "ks"), _plus("b", "r", "ks"), _plus("t", "b", "ks")],
            _WORLD_AND_KENYA,
            id="((W-K)+K)+K",
        ),
        pytest.param(
            [_plus("two", "ks", "ks"), _plus("t", "two", "ws")], _WORLD_AND_KENYA, id="(K+K)+W"
        ),
        pytest.param(
            [_plus("two", "ks", "ks"), _less("one", "two", "ks"), _plus("t", "one", "ws")],
            _WORLD_AND_KENYA,
            id="((K+K)-K)+W",
        ),
        pytest.param(
            [
                _plus("ww", "ws", "ws"),
                _plus("kk", "ks", "ks"),
                _less("r", "ww", "kk"),
                _plus("t", "r", "kk"),
            ],
            200,
            id="(2W-2K)+2K",
        ),
        pytest.param(
            [
                _plus("kk", "ks", "ks"),
                _less("r", "ws", "kk"),
                _plus("b", "r", "ks"),
                _plus("t", "b", "ks"),
            ],
            100,
            id="(W-2K)+K+K",
        ),
        pytest.param(
            [_less("r", "ws", "ks"), _less("t", "r", "ks")],
            ("country/KEN", "country/KEN"),
            id="(W-K)-K",
        ),
        pytest.param(
            [_plus("kk", "ks", "ks"), _plus("t", "kk", "ks")],
            ("country/KEN", "country/KEN"),
            id="(K+K)+K",
        ),
        pytest.param(
            [_less("r", "ws", "ks"), _less("t", "r", "es")],
            ("EasternAfrica", "country/KEN"),
            id="(W-K)-E",
        ),
        pytest.param([_less("r", "ws", "ks"), _less("t", "r", "ns")], 93, id="(W-K)-N"),
        pytest.param([_less("r", "ks", "ws"), _plus("t", "r", "ws")], 3, id="(K-W)+W"),
        pytest.param(
            [_less("r", "ks", "ws"), _plus("t", "r", "ns")],
            -93,
            id="(K-W)+N",
        ),
        # One amount that two different values add.
        pytest.param([_less("r", "ws", "ks"), _plus("t", "r", "ws")], _TWICE_WORLD, id="(W-K)+W"),
        pytest.param(
            [_less("r", "ws", "ks"), _less("q", "ws", "ns"), _plus("t", "r", "q")],
            _TWICE_WORLD,
            id="(W-K)+(W-N)",
        ),
        pytest.param(
            [_plus("kn", "ks", "ns"), _plus("t", "kn", "ks")],
            ("country/KEN", "country/KEN"),
            id="(K+N)+K",
        ),
    ],
)
@pytest.mark.parametrize("stored", [False, True], ids=["one-definition", "stored"])
def test_a_value_counts_an_amount_as_often_as_its_steps_say(steps, outcome, stored):
    """A stored case reads its last step's sides from two stored results."""
    needed, derived = [*_SUMS, *steps], None
    if stored:
        *before, last = needed
        derived = {}
        for name, side in (("c", last["input"]), ("d", last["of"])):
            at = next(index for index, step in enumerate(before) if step["as"] == side)
            derived[name] = ("a", _needed(before[: at + 1]))
        same = last["input"] == last["of"]
        needed = [{**last, "input": "c", "of": "c" if same else "d"}]
        if same:
            del derived["d"]
    else:
        needed = _needed(needed)

    if not isinstance(outcome, tuple):
        assert _built(_FOUR, steps=needed, lines=_BY_PLACE, derived=derived) == [outcome]
        return
    with pytest.raises(AnalysisRefused) as refused:
        _built(_FOUR, steps=needed, lines=_BY_PLACE, derived=derived)
    assert refused.value.refusal.fix["amounts_of"] == list(outcome)
    detail = step_refusal_detail(refused.value, {"steps": needed}, lines={"a": _BY_PLACE})
    verb = "take away" if refused.value.refusal.fix["taken_away"] else "count"
    assert detail.startswith(f"The result of the step t would {verb} two values for 2020")
    assert refused.value.refusal.fix["same_data"] is (outcome[0] == outcome[1])
    assert ("count the same data" in detail) is (outcome[0] == outcome[1])
    assert "filter step" not in detail


def _needed(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Those of `steps` that the last one reads, itself included."""
    named, wanted = {step["as"]: step for step in steps}, [steps[-1]["as"]]
    for name in wanted:
        wanted += [
            named[name][side]
            for side in ("input", "of")
            if named[name].get(side) in named and named[name][side] not in wanted
        ]
    return [step for step in steps if step["as"] in wanted]


@pytest.mark.parametrize(
    ("steps", "outcome"),
    [
        pytest.param([_plus("t", "ks", "ns")], 7, id="tops-apart"),
        pytest.param([_less("t", "ws", "ks")], 97, id="a-top-less-another"),
        pytest.param([_plus("t", "ks", "ws")], None, id="tops-that-overlap"),
        pytest.param([_less("r", "ws", "ks"), _plus("t", "r", "ks")], None, id="a-top-added-back"),
        pytest.param(
            [
                _summed("full", "w"),
                _summed("part", "k"),
                _less("rest", "full", "part"),
                _share("one", "part", "full"),
                _share("other", "rest", "full"),
                _plus("t", "one", "other"),
            ],
            None,
            id="shares-of-a-part-and-the-rest",
        ),
        pytest.param(
            [
                _summed("full", "w"),
                _summed("part", "k"),
                _share("one", "part", "full"),
                _share("other", "full", "full"),
                _less("t", "other", "one"),
            ],
            97,
            id="a-share-less-another",
        ),
        pytest.param([_summed("n1", "n"), _plus("t", "ks", "n1")], 7, id="a-top-and-a-sum-apart"),
        pytest.param([_summed("n1", "n"), _plus("t", "n1", "ks")], 7, id="a-sum-and-a-top-apart"),
        pytest.param([_summed("w1", "w"), _plus("t", "ks", "w1")], None, id="a-top-in-a-sum"),
        pytest.param(
            [_summed("w1", "w"), _less("r", "w1", "ks"), _plus("t", "r", "ns")],
            None,
            id="a-sum-less-a-top-and-a-top",
        ),
    ],
)
def test_a_figure_that_is_no_plain_sum_is_added_only_to_places_apart(steps, outcome):
    needed = _needed([*_TOPS, *steps])
    if outcome is not None:
        assert _built(_THREE, steps=needed, lines=_BY_PLACE) == pytest.approx([outcome])
        return
    with pytest.raises(AnalysisRefused) as refused:
        _built(_THREE, steps=needed, lines=_BY_PLACE)
    assert refused.value.refusal.fix["in_part"]
    detail = step_refusal_detail(refused.value, {"steps": needed}, lines={"a": _BY_PLACE})
    assert "is not known" in detail and "includes" not in detail


@pytest.mark.parametrize(
    ("inputs", "steps", "shared"),
    [
        (
            (_in("2020", _KENYA), _in("2020", _KENYA)),
            [_summed("x", "a"), _summed("y", "b"), _plus("t", "x", "y")],
            ["country/KEN", "country/KEN"],
        ),
        (
            (_in("2020", ("country/KEN", 5.0), ("Earth", 5.0)),),
            [*_KENYA_SUM, *_WORLD_SUM, _plus("t", "ks", "ws")],
            ["Earth", "country/KEN"],
        ),
    ],
    ids=["two-datasets", "a-place-and-its-region"],
)
def test_two_results_with_equal_figures_are_not_one(inputs, steps, shared):
    with pytest.raises(AnalysisRefused) as refused:
        _built(*inputs, steps=steps, lines=_BY_PLACE)

    assert refused.value.refusal.fix["amounts_of"] == shared


@pytest.mark.parametrize("sides", [("ws", "c"), ("c", "ws")])
def test_a_difference_from_a_stored_result_that_cannot_be_read_is_refused(sides):
    steps = [*_WORLD_SUM, _less("t", *sides)]

    with pytest.raises(AnalysisRefused) as refused:
        _built(_THREE, steps=steps, lines=_BY_PLACE, derived={"c": ("a", None)})

    detail = step_refusal_detail(refused.value, {"steps": steps}, lines={"a": _BY_PLACE})
    assert "what they add up is not known" in detail
    assert "repeat its steps here" in detail and "fewer rows" in detail


def test_a_difference_from_a_stored_sum_computes_no_input_again(monkeypatch):
    monkeypatch.setattr(
        StoredVersions, "_read_again", lambda *_, **__: pytest.fail("the sum was computed again")
    )
    stored = {"c": ("a", _WORLD_SUM), "d": ("a", _KENYA_SUM)}

    built = _built(_THREE, steps=[_less("t", "c", "d")], lines=_BY_PLACE, derived=stored)

    assert built == [97]


def _growth(name: str, source: str) -> dict[str, Any]:
    return {
        "as": name,
        "op": "growth",
        "input": source,
        "operation": "difference",
        "period": {"from": 2019, "to": 2020},
    }


_GROWN = {
    "wg": [_only("w", "Earth"), _growth("wg", "w")],
    "kg": [_only("k", "country/KEN"), _growth("kg", "k")],
    "ng": [_only("n", "country/NGA"), _growth("ng", "n")],
}


@pytest.mark.parametrize("stored", [False, True], ids=["one-definition", "stored"])
@pytest.mark.parametrize(
    ("first", "second", "outcome"), [("kg", "ng", 4), ("kg", "wg", _WORLD_AND_KENYA)]
)
def test_a_stored_growth_is_read_off_its_rows(first, second, outcome, stored, monkeypatch):
    rows = [
        *_in("2019", ("country/KEN", 2.0), ("country/NGA", 1.0), ("Earth", 90.0)),
        *_in("2020", _KENYA, _NIGERIA, _WORLD),
    ]
    totals = [_summed("one", first), _summed("two", second), _plus("t", "one", "two")]
    steps, derived = [*_GROWN[first], *_GROWN[second], *totals], None
    if stored:
        steps = [_summed("one", "c"), _summed("two", "d"), totals[-1]]
        derived = {"c": ("a", _GROWN[first]), "d": ("a", _GROWN[second])}
        monkeypatch.setattr(
            build, "compute_analysis", lambda *_, **__: pytest.fail("a growth was computed again")
        )

    if not isinstance(outcome, tuple):
        assert _built(rows, steps=steps, lines=_BY_PLACE, derived=derived) == [outcome]
        return
    with pytest.raises(AnalysisRefused) as refused:
        _built(rows, steps=steps, lines=_BY_PLACE, derived=derived)
    assert refused.value.refusal.fix["amounts_of"] == list(outcome)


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

    assert refused.value.refusal.fix["amounts_of"] == ["country/KEN", "Earth"]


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
    assert f"step {name} would " in detail


def _amounts_of(place: str, side: int, reporter: str | None) -> dict[str, Any]:
    return {
        "amounts.cell": 0,
        "amounts.side": side,
        "amounts.count": 1,
        "amounts.part": 0,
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


def test_a_refusal_names_one_pair_however_its_rows_come():
    held = _Places(
        store=cast(Any, None), reads={}, enrichment=_enrichment(), held={}, groupby_index=None
    )
    rows = [
        _amounts_of(place, side, None)
        for side in (0, 1, 2)
        for place in ("country/KEN", "country/NGA", "EasternAfrica", "Earth", "wikidataId/Q9")
    ]

    def named(rows: list[dict[str, Any]]) -> dict[str, Any]:
        with pytest.raises(AnalysisRefused) as refused:
            refuse_shared(pa.Table.from_pylist(rows), memberships=held.memberships)
        return refused.value.refusal.fix

    assert named(rows) == named(rows[::-1]) == named(rows[7:] + rows[:7])


def _unread(count: int) -> tuple[list[str], _Places]:
    """`count` places whose types cannot be told, and the versions that would add them up."""
    places = [f"wikidataId/Q9{number:05}" for number in range(count)]
    return places, _Places(
        store=cast(Any, None), reads={}, enrichment=_enrichment(), held={}, groupby_index=None
    )


def test_places_nothing_is_known_of_give_one_overlap_for_them_all():
    places, held = _unread(5_000)

    [found] = held.memberships.places(places)

    assert found.unsure == (frozenset(places), frozenset(places))
    assert len(set(found.places)) == 2


@pytest.mark.parametrize(
    ("years", "refuses"), [(("2020", "2020"), True), (("2019", "2020"), False)]
)
@pytest.mark.parametrize("role", ["observationAbout", "financingProvider"])
def test_many_places_or_parties_nothing_is_known_of_take_no_pair_for_each_two(years, refuses, role):
    places, held = _unread(5_000)
    cells = pa.Table.from_pylist(
        [
            {
                **_amounts_of("country/KEN", index % 2, None),
                "time_period": years[index % 2],
                role: place,
            }
            for index, place in enumerate(places)
        ]
    )

    memberships = replace(held.memberships, party=lambda *_: PartyCells())

    tracemalloc.start()
    try:
        if refuses:
            with pytest.raises(AnalysisRefused) as refused:
                refuse_shared(cells, memberships=memberships)
            assert refused.value.refusal.fix["shared_member"] is None
        else:
            refuse_shared(cells, memberships=memberships)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # A row for each of the 12.5 million pairs would take more than 1 GB.
    assert peak < 50_000_000


def test_a_stored_result_beside_the_dataset_it_was_made_from_counts_an_amount_once():
    steps = [_only("w", "Earth"), _both("t", "c", "w")]

    with pytest.raises(AnalysisRefused) as refused:
        _built(_THREE, steps=steps, lines=_BY_PLACE, derived={"c": ("a", _KENYA_SUM)})
    assert refused.value.refusal.fix["amounts_of"] == ["Earth", "country/KEN"]


def test_many_untyped_places_beside_parts_of_many_countries_are_kept_once():
    """Each country with parts is a kind for each level, which all overlap the untyped places."""
    countries = sorted(place_members().countries)[:200]
    parts = {
        f"wikidataId/Q8{level}{at:03}": ((f"AdministrativeArea{level}",), (country,))
        for level in (1, 2)
        for at, country in enumerate(countries)
    }
    untyped = [f"wikidataId/Q9{number:05}" for number in range(5_000)]
    graph = FakeMintGraphReader(
        arcs={
            ref: {"typeOf": types, "containedInPlace": containers}
            for ref, (types, containers) in parts.items()
        }
    )
    found = PlaceOverlaps(enrichment=EnrichmentLookup(cast(Any, graph)))
    memberships = Memberships(parties=lambda _: None, places=found)
    # Each place has a sector of its own, so no two may be one amount.
    cells = pa.Table.from_pylist(
        [
            {**_amounts_of(place, number % 2, None), "stat_var_sector": f"s{number}"}
            for number, place in enumerate([*untyped, *parts])
        ]
    )
    list(found([*untyped, *parts]))

    tracemalloc.start()
    try:
        refuse_shared(cells, memberships=memberships)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # The two sets of places kept for each pair of kinds took 320 MB.
    assert peak < 30_000_000
