"""What the evaluation of a derived build says its values count twice, and what it reads of a
derived input to say it."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import Any, cast

import pytest
from dfo_frame_grammar.grammar import UnitRequest

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.kernel.memberships import CountedTwice, CoveringAmount, Cut
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_analysis_engine.run import shared_amounts
from dfo_analysis_engine.run.amounts import covering_amount
from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.analysis import counted_twice
from dfo_apis.datasets.analysis.builds import inputs_again
from dfo_apis.datasets.analysis.builds.findings import (
    PlacesOverlap,
)
from dfo_apis.datasets.analysis.builds.inputs_again import read_inputs_again
from dfo_apis.datasets.analysis.builds.plan import compute_plan
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import InputVersion, calculation_plan
from dfo_apis.datasets.analysis.runner import computing
from dfo_apis.datasets.serving.builds.native_units import NativeBasis
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError, GraphReadError
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets.analysis.builds._inputs import (
    IN_CURRENT_PRICES,
    OwnInputs,
    no_store,
    warnings_of,
)
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _canonical as canonical_definition,
)
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.apis.v2.support import facts_of

# UNICEF's Middle East and North Africa, which no list declares.
_NO_LIST = "undata-geo/G00152000"

_COUNTRY = ("Country",)
_REGION = ("UNGeoRegion",)
_TYPES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "Earth": (("Place",), ()),
    "africa": (("Continent",), ("Earth",)),
    "europe": (("Continent",), ("Earth",)),
    "EasternAfrica": (_REGION, ("africa", "Earth")),
    "WesternAfrica": (_REGION, ("africa", "Earth")),
    "NorthernEurope": (_REGION, ("europe", "Earth")),
    "WorldBankLowIncome": (("WorldBankIncomeGroup",), ()),
    _NO_LIST: (("GeoRegion",), ("Earth",)),
    "country/KEN": (_COUNTRY, ("EasternAfrica", "africa")),
    "country/NGA": (_COUNTRY, ("WesternAfrica", "africa")),
    "country/USA": (_COUNTRY, ("northamerica",)),
}

# The manifest of a base whose amounts are in current prices.
_NOMINAL = {"definition": {"identity": {"shape": {"measurement_qualifier": "Nominal"}}}}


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
        stored_inputs=no_store(),
        reads={},
        enrichment=_enrichment(),
        held={},
        groupby_index=current_release().views.code_index,
    )

    reading = source.reading({"inputs": dict.fromkeys(inputs, _dataset("a")), "steps": steps})

    assert reading.compares is compares


def test_an_input_computed_again_is_priced_beside_those_already_held():
    derived = {"c": ("a", _KENYA_SUM), "d": ("a", _NIGERIA_SUM)}

    def computed(*names: str) -> tuple[list[int], _Places]:
        source = _Places(
            stored_inputs=no_store(),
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
        read_inputs_again(source, {"inputs": {}, "steps": [_sum()]}, versions, permit=permit)
        return prices, source

    [alone], _ = computed("d")
    [_, after], both = computed("c", "d")

    kept = both.shared.computed_again["cv_" + "c" * 32]
    assert kept is not None and kept.amounts is not None and kept.amounts.nbytes > 0
    assert after - alone == kept.frame.table.nbytes + kept.amounts.nbytes


def test_two_totals_say_a_member_was_in_one_of_them_only_in_some_years():
    steps = [
        _only("l", "WorldBankLowIncome"),
        _summed("ls", "l"),
        *_NIGERIA_SUM,
        _both("t", "ls", "ns"),
    ]
    rows = _in("2020", ("WorldBankLowIncome", 5.0), _NIGERIA)

    values, found = _built(rows, steps=steps, lines=_BY_PLACE)

    assert values == [9] and found is not None
    assert (found.member, found.in_some_years) == ("country/NGA", "WorldBankLowIncome")


_BY_PLACE = Lines(keys=frozenset({"place"}), base=True)
type _Row = tuple[str, str, float]
_KENYA, _NIGERIA, _WORLD = ("country/KEN", 3.0), ("country/NGA", 4.0), ("Earth", 100.0)


def _in(year: str, *places: tuple[str, float]) -> list[_Row]:
    return [(place, year, value) for place, value in places]


@dataclass(kw_only=True)
class _Places(OwnInputs, StoredVersions):
    """`StoredVersions` over `held`, the rows of each dataset's one version, each dataset's of
    one variable. `derived` gives the steps of a version computed from another dataset, whose
    rows are the ones those steps give, or None for one whose definition is gone."""

    held: dict[str, list[_Row]]
    variables: dict[str, str] = field(default_factory=dict)
    derived: dict[str, tuple[str, list[dict[str, Any]] | None]] = field(default_factory=dict)

    def version(self, version_id: str) -> Any:
        if version_id not in self.stored_inputs.versions:
            self.stored_inputs.versions[version_id] = self._row(version_id)
        return self.stored_inputs.versions[version_id]

    def calculation(self, version: Any) -> Any:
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
        return version_stand_in(
            dataset_id=dataset_id,
            version_id=version_id,
            inputs={} if source is None else {"a": source.replace("spec_", "cv_")},
            resolved_periods=None,
            manifest=_NOMINAL if source is None else None,
            facts=facts_of(build=IN_CURRENT_PRICES),
        )

    def _definition(self, dataset_id: str) -> Any:
        return {}

    def rows(self, version: Any) -> int:
        return len(self.held.get(version.dataset_id, ()))

    def stored_frame(self, version: Any) -> Any:
        if version.dataset_id in self.derived:
            source, steps = self.derived[version.dataset_id]
            return self.computed(source, steps or _NIGERIA_SUM)
        variable = self.variables.get(version.dataset_id, "dcid:SV")
        held = self.held[version.dataset_id]
        # A row of four cells states a reporter after its place.
        named = ("observationAbout", "reporter")[: len(held[0]) - 2]
        return frame_of_rows(
            ("stat_var", *named, "time_period", "value", "unit"),
            [(variable, *row, "USD") for row in held],
        )

    def computed(self, source: str, steps: list[dict[str, Any]]) -> Any:
        """The frame `steps` give over the dataset `source`."""
        version = InputVersion(dataset_id=source, version_id=source.replace("spec_", "cv_"))
        definition = canonical_definition(
            {"identity_version": 2, "inputs": {"a": source}, "steps": steps}
        )
        request = calculation_plan(definition, versions={"a": version}, lines={"a": _BY_PLACE})
        return compute_plan(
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
) -> tuple[list[float], CountedTwice | Cut | None]:
    """The values `steps` give, and what they count twice or why that is not known, over `inputs`, named `a` and `b` and each with `lines`, as a
    derived build computes them. `derived` names inputs computed from another by steps, each
    with one line, and `variables` gives an input's variable."""
    evaluation = _evaluated(*inputs, steps=steps, lines=lines, variables=variables, derived=derived)
    values = sorted(row["value"] for row in evaluation.frame.table.to_pylist())
    checked = evaluation.counted_twice
    return values, checked.found or checked.cut


def _evaluated(
    *inputs: list[_Row],
    steps: list[dict[str, Any]],
    lines: Lines,
    variables: dict[str, str] | None = None,
    derived: dict[str, tuple[str, list[dict[str, Any]] | None]] | None = None,
) -> Evaluation:
    """The evaluation behind `_built`, which states what its values add up."""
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
    request = calculation_plan(
        definition,
        versions=versions,
        lines={name: one_line if name in computed else lines for name in versions},
    )
    source = _Places(
        stored_inputs=no_store(),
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
    read_inputs_again(source, definition, versions)
    memberships = replace(source.memberships, states_result=True)
    return compute_plan(request, source=source, memberships=memberships).evaluation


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
    assert _built(rows, steps=steps, lines=_BY_PLACE) == (pytest.approx(values), None)


def _refs(found: CountedTwice | Cut | None) -> set[str] | None:
    """The places `found` names, empty where the check could not be made."""
    return set() if isinstance(found, Cut) else found and set(found.refs)


@pytest.mark.parametrize(
    ("rows", "steps", "values", "named"),
    [
        (_in("2020", _KENYA, _WORLD), [_sum()], [103], {"Earth", "country/KEN"}),
        (
            _in("2020", _KENYA, _WORLD),
            [_sum(operation="mean")],
            [51.5],
            {"Earth", "country/KEN"},
        ),
        (
            _in("2020", ("EasternAfrica", 5.0), ("WorldBankLowIncome", 6.0)),
            [_sum()],
            [11],
            {"EasternAfrica", "WorldBankLowIncome"},
        ),
        (_in("2020", (_NO_LIST, 5.0), _KENYA), [_sum()], [8], {_NO_LIST, "country/KEN"}),
    ],
    ids=["sum", "mean", "regions-that-share-a-country", "no-list"],
)
def test_a_step_adds_up_places_that_share_amounts_and_names_them(rows, steps, values, named):
    built, found = _built(rows, steps=steps, lines=_BY_PLACE)

    assert (built, _refs(found)) == (values, named)


@pytest.mark.parametrize("operation", ["share", "quotient"])
def test_a_share_divides_by_the_sum_of_places_of_one_level_alone(operation):
    share = {**_share("s", "k", "a"), "operation": operation}
    steps = [_only("k", "country/KEN"), share]

    values, found = _built(_in("2020", _KENYA, _NIGERIA), steps=steps, lines=_BY_PLACE)
    codes = []
    # The graph states no type for the second place.
    for other in (_WORLD, ("country/ZZZ", 100.0)):
        with pytest.raises(AnalysisRefused) as refused:
            _built(_in("2020", _KENYA, other), steps=steps, lines=_BY_PLACE)
        codes.append(refused.value.code)

    assert values == [pytest.approx((100 if operation == "share" else 1) * 3 / 7)]
    assert found is None
    assert codes == [RefusalCode.PLACE_LEVELS_MIXED] * 2


def test_a_keyed_quotient_divides_by_the_places_of_one_level_it_does_not_match_on():
    lines = Lines(keys=frozenset({"place", "reporter"}), base=True)
    quotient = {**_share("s", "a", "b"), "operation": "quotient", "by": "reporter"}
    steps = [{**quotient, "match": "keyed"}]
    numerator = [("country/KEN", "country/USA", "2020", 14.0)]

    def over(*places: tuple[str, float]) -> list[float]:
        of = [(place, "country/USA", "2020", value) for place, value in places]
        return _built(cast(Any, numerator), cast(Any, of), steps=steps, lines=lines)[0]

    assert over(_KENYA, _NIGERIA) == [2]
    with pytest.raises(AnalysisRefused) as refused:
        over(_KENYA, _WORLD)
    assert refused.value.code is RefusalCode.PLACE_LEVELS_MIXED


def test_a_compare_adds_one_place_of_each_input_and_names_two_that_share_amounts():
    step = {"as": "both", "op": "compare", "input": "a", "of": "b", "operation": "sum"}
    one_place = Lines(keys=frozenset(), base=True)
    kenya = _in("2020", _KENYA)

    assert _built(kenya, _in("2020", _NIGERIA), steps=[step], lines=one_place) == ([7], None)
    values, found = _built(kenya, _in("2020", _WORLD), steps=[step], lines=one_place)
    assert values == [103]
    assert found is not None and found.member == "country/KEN"
    less = {**step, "operation": "difference"}
    assert _built(kenya, _in("2020", _WORLD), steps=[less], lines=one_place) == ([-97], None)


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
    assert built == ([15], None)
    # Of one variable, Kenya is the same place in both datasets.
    assert _built(male, female, steps=pair, lines=_BY_PLACE)[0] == [15]


def test_a_sum_of_stored_results_reads_what_each_adds_up():
    kenya, nigeria, world = (("a", steps) for steps in (_KENYA_SUM, _NIGERIA_SUM, _WORLD_SUM))
    step = [_both("t", "c", "d")]

    apart = _built(_THREE, steps=step, lines=_BY_PLACE, derived={"c": kenya, "d": nigeria})
    assert apart == ([7], None)
    for other, named in (({"d": world}, {"Earth", "country/KEN"}), ({"d": ("a", None)}, set())):
        _, found = _built(_THREE, steps=step, lines=_BY_PLACE, derived={"c": kenya, **other})
        assert _refs(found) == named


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


# World is 100, Kenya 3, Nigeria 4 and Eastern Africa 6. A case gives the figure the last step
# has, and the two places it counts twice.
@pytest.mark.parametrize(
    ("steps", "figure", "named"),
    [
        pytest.param([_plus("t", "ks", "ns")], 7, None, id="K+N"),
        pytest.param([_plus("t", "ks", "ks")], 6, None, id="K+K"),
        pytest.param([_less("t", "ws", "ks")], 97, None, id="W-K"),
        pytest.param([_plus("t", "ks", "ws")], 103, {"Earth", "country/KEN"}, id="K+W"),
        pytest.param([_plus("t", "ks", "w")], 103, {"Earth", "country/KEN"}, id="K+W-as-read"),
        pytest.param(
            [_KENYA_AND_NIGERIA, _summed("kns", "kn"), _plus("t", "kns", "ws")],
            107,
            {"Earth", "country/KEN"},
            id="sum-of-K-N+W",
        ),
        pytest.param([_less("r", "ws", "ks"), _plus("t", "r", "ks")], 100, None, id="(W-K)+K"),
        pytest.param(
            [_less("r", "ws", "ks"), _plus("t", "r", "ns")],
            101,
            {"Earth", "country/NGA"},
            id="(W-K)+N",
        ),
        pytest.param(
            [_less("r", "ks", "ns"), _less("t", "ws", "r")],
            101,
            {"Earth", "country/NGA"},
            id="W-(K-N)",
        ),
        pytest.param([_less("r", "ws", "ks"), _less("t", "ws", "r")], 3, None, id="W-(W-K)"),
        pytest.param(
            [_less("r", "ws", "ks"), _plus("two", "ks", "ks"), _plus("t", "r", "two")],
            103,
            {"Earth", "country/KEN"},
            id="(W-K)+(K+K)",
        ),
        pytest.param(
            [_less("r", "ws", "ks"), _plus("b", "r", "ks"), _plus("t", "b", "ks")],
            103,
            {"Earth", "country/KEN"},
            id="((W-K)+K)+K",
        ),
        pytest.param(
            [_plus("two", "ks", "ks"), _plus("t", "two", "ws")],
            106,
            {"Earth", "country/KEN"},
            id="(K+K)+W",
        ),
        pytest.param(
            [_plus("two", "ks", "ks"), _less("one", "two", "ks"), _plus("t", "one", "ws")],
            103,
            {"Earth", "country/KEN"},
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
            None,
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
            None,
            id="(W-2K)+K+K",
        ),
        pytest.param(
            [_less("r", "ws", "ks"), _less("t", "r", "ks")], 94, {"country/KEN"}, id="(W-K)-K"
        ),
        pytest.param(
            [_plus("kk", "ks", "ks"), _plus("t", "kk", "ks")], 9, {"country/KEN"}, id="(K+K)+K"
        ),
        pytest.param(
            [_less("r", "ws", "ks"), _less("t", "r", "es")],
            91,
            {"EasternAfrica", "country/KEN"},
            id="(W-K)-E",
        ),
        pytest.param([_less("r", "ws", "ks"), _less("t", "r", "ns")], 93, None, id="(W-K)-N"),
        pytest.param([_less("r", "ks", "ws"), _plus("t", "r", "ws")], 3, None, id="(K-W)+W"),
        pytest.param([_less("r", "ks", "ws"), _plus("t", "r", "ns")], -93, None, id="(K-W)+N"),
        # One amount that two different values add.
        pytest.param([_less("r", "ws", "ks"), _plus("t", "r", "ws")], 197, {"Earth"}, id="(W-K)+W"),
        pytest.param(
            [_less("r", "ws", "ks"), _less("q", "ws", "ns"), _plus("t", "r", "q")],
            193,
            {"Earth"},
            id="(W-K)+(W-N)",
        ),
        pytest.param(
            [_plus("kn", "ks", "ns"), _plus("t", "kn", "ks")], 10, {"country/KEN"}, id="(K+N)+K"
        ),
    ],
)
@pytest.mark.parametrize("stored", [False, True], ids=["one-definition", "stored"])
def test_a_value_counts_an_amount_as_often_as_its_steps_say(steps, figure, named, stored):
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

    values, found = _built(_FOUR, steps=needed, lines=_BY_PLACE, derived=derived)
    assert (values, _refs(found)) == ([figure], named)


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
    ("steps", "figure", "named"),
    [
        pytest.param([_plus("t", "ks", "ns")], 7, None, id="tops-apart"),
        pytest.param([_less("t", "ws", "ks")], 97, None, id="a-top-less-another"),
        pytest.param(
            [_plus("t", "ks", "ws")], 103, {"Earth", "country/KEN"}, id="tops-that-overlap"
        ),
        pytest.param(
            [_less("r", "ws", "ks"), _plus("t", "r", "ks")], 100, None, id="a-top-added-back"
        ),
        pytest.param(
            [
                _summed("full", "w"),
                _summed("part", "k"),
                _less("rest", "full", "part"),
                _share("one", "part", "full"),
                _share("other", "rest", "full"),
                _plus("t", "one", "other"),
            ],
            100,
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
            None,
            id="a-share-less-another",
        ),
        pytest.param(
            [_summed("n1", "n"), _plus("t", "ks", "n1")], 7, None, id="a-top-and-a-sum-apart"
        ),
        pytest.param(
            [_summed("n1", "n"), _plus("t", "n1", "ks")], 7, None, id="a-sum-and-a-top-apart"
        ),
        pytest.param(
            [_summed("w1", "w"), _plus("t", "ks", "w1")],
            103,
            {"Earth", "country/KEN"},
            id="a-top-in-a-sum",
        ),
        pytest.param(
            [_summed("w1", "w"), _less("r", "w1", "ks"), _plus("t", "r", "ns")],
            101,
            {"Earth", "country/NGA"},
            id="a-sum-less-a-top-and-a-top",
        ),
    ],
)
def test_a_figure_that_is_no_plain_sum_is_checked_beside_other_places(steps, figure, named):
    needed = _needed([*_TOPS, *steps])
    values, found = _built(_THREE, steps=needed, lines=_BY_PLACE)

    assert (values, _refs(found)) == (pytest.approx([figure]), named)


@pytest.mark.parametrize(
    ("inputs", "steps", "figure", "shared"),
    [
        (
            (_in("2020", _KENYA), _in("2020", _KENYA)),
            [_summed("x", "a"), _summed("y", "b"), _plus("t", "x", "y")],
            6,
            None,
        ),
        (
            (_in("2020", ("country/KEN", 5.0), ("Earth", 5.0)),),
            [*_KENYA_SUM, *_WORLD_SUM, _plus("t", "ks", "ws")],
            10,
            {"Earth", "country/KEN"},
        ),
    ],
    ids=["two-datasets", "a-place-and-its-region"],
)
def test_two_results_with_equal_figures_are_not_one(inputs, steps, figure, shared):
    values, found = _built(*inputs, steps=steps, lines=_BY_PLACE)

    assert (values, _refs(found)) == ([figure], shared)


@pytest.mark.parametrize("sides", [("ws", "c"), ("c", "ws")])
def test_a_sum_with_a_stored_result_that_cannot_be_read_could_not_be_checked(sides):
    steps = [*_WORLD_SUM, _both("t", *sides)]

    values, found = _built(_THREE, steps=steps, lines=_BY_PLACE, derived={"c": ("a", None)})

    assert (values, found) == ([104], Cut.LASTING)


@pytest.mark.parametrize(("spare", "named"), [(1, {"country/KEN"}), (0, set())])
def test_a_build_compares_no_amounts_past_those_its_price_counts(spare, named, monkeypatch):
    """The two inputs have a row each, and add up three. The price counts none of them."""
    compared: list[int] = []
    coded = shared_amounts._coded

    def counting(added: Any, **kwargs: Any) -> Any:
        compared.append(sum(len(each.cells) for each in added))
        return coded(added, **kwargs)

    monkeypatch.setattr(shared_amounts, "_coded", counting)
    monkeypatch.setattr(computing, "UNPRICED_AMOUNT_ROWS", spare)
    stored = {"c": ("a", _REST), "d": ("a", _KENYA_SUM)}

    values, found = _built(_THREE, steps=[_less("t", "c", "d")], lines=_BY_PLACE, derived=stored)

    assert (values, _refs(found)) == ([94], named)
    assert (3 in compared) is bool(named)


def test_a_difference_of_stored_sums_computes_no_input_again(monkeypatch):
    monkeypatch.setattr(
        inputs_again, "_read_again", lambda *_, **__: pytest.fail("the sum was computed again")
    )
    stored = {"c": ("a", _WORLD_SUM), "d": ("a", _KENYA_SUM)}

    built = _built(_THREE, steps=[_less("t", "c", "d")], lines=_BY_PLACE, derived=stored)

    assert built == ([97], None)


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
    ("first", "second", "figure", "named"),
    [("kg", "ng", 4, None), ("kg", "wg", 11, {"Earth", "country/KEN"})],
)
def test_a_stored_growth_counts_what_its_definition_does(first, second, figure, named, stored):
    rows = [
        *_in("2019", ("country/KEN", 2.0), ("country/NGA", 1.0), ("Earth", 90.0)),
        *_in("2020", _KENYA, _NIGERIA, _WORLD),
    ]
    totals = [_summed("one", first), _summed("two", second), _plus("t", "one", "two")]
    steps, derived = [*_GROWN[first], *_GROWN[second], *totals], None
    if stored:
        steps = [_summed("one", "c"), _summed("two", "d"), totals[-1]]
        derived = {"c": ("a", _GROWN[first]), "d": ("a", _GROWN[second])}

    values, found = _built(rows, steps=steps, lines=_BY_PLACE, derived=derived)

    assert (values, _refs(found)) == ([figure], named)


@pytest.mark.parametrize(("period", "read"), [({"last": 2}, True), ({"latest": 0}, False)])
def test_a_rank_reads_what_its_input_adds_up_only_where_it_sums_periods(period, read):
    source = _Places(
        stored_inputs=no_store(),
        reads={},
        enrichment=_enrichment(),
        groupby_index=current_release().views.code_index,
        held={_dataset("a"): _THREE},
        derived={_dataset("c"): (_dataset("a"), _KENYA_SUM)},
    )
    version = InputVersion(dataset_id=_dataset("c"), version_id="cv_" + "c" * 32)
    ranked = {"as": "r", "op": "rank", "input": "c", "period": period}

    read_inputs_again(source, {"inputs": {}, "steps": [ranked]}, {"c": version})

    assert (source.shared.computed_again[version.version_id] is not None) is read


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

    assert _built(rows, steps=steps, lines=_BY_PLACE) == ([10], None)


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

    values, found = _built(
        _THREE, other, steps=steps, lines=_BY_PLACE, variables={"b": "dcid:Other"}
    )

    assert (values, _refs(found)) == ([92], {"Earth", "country/KEN"})


def test_a_stored_result_beside_the_dataset_it_was_made_from_counts_an_amount_twice():
    steps = [_only("w", "Earth"), _both("t", "c", "w")]

    values, found = _built(_THREE, steps=steps, lines=_BY_PLACE, derived={"c": ("a", _KENYA_SUM)})

    assert (values, _refs(found)) == ([103], {"Earth", "country/KEN"})


def test_the_places_named_do_not_depend_on_the_order_of_the_rows():
    """The check names the first two it meets, and a frame has its rows in one order."""
    places = ("country/KEN", "country/NGA", "EasternAfrica", "WesternAfrica", _NO_LIST, "Earth")
    rows = _in("2020", *((place, 1.0) for place in places))

    found = [
        _built(ordered, steps=[_sum()], lines=_BY_PLACE)[1]
        for ordered in (rows, rows[::-1], rows[3:] + rows[:3])
    ]

    assert found[0] is not None and len(found[0].refs) == 2
    assert found[1:] == [found[0]] * 2


_LABELS = {"country/KEN": {"label": "Kenya"}, "Earth": {"label": "World"}}
_KENYA_NODE = {"id": "country/KEN", "label": "Kenya"}
_WORLD_NODE = {"id": "Earth", "label": "World"}


@pytest.mark.parametrize(
    ("found", "params"),
    [
        (
            CountedTwice(refs=("Earth", "country/KEN"), member="country/KEN", period="2020"),
            {"members": [_WORLD_NODE, _KENYA_NODE], "shared": _KENYA_NODE, "period": "2020"},
        ),
        (
            CountedTwice(refs=("country/KEN", "country/KEN"), member="country/KEN"),
            {"members": [_KENYA_NODE], "shared": _KENYA_NODE},
        ),
        (
            CountedTwice(
                refs=("WorldBankLowIncome", "country/KEN"),
                member="country/KEN",
                in_some_years="WorldBankLowIncome",
            ),
            {
                "members": [
                    {"id": "WorldBankLowIncome", "label": "a member with no name"},
                    _KENYA_NODE,
                ],
                "shared": _KENYA_NODE,
                "in_some_years_of": "WorldBankLowIncome",
            },
        ),
        (
            CountedTwice(refs=(_NO_LIST, "country/KEN")),
            {"members": [{"id": _NO_LIST, "label": "a member with no name"}, _KENYA_NODE]},
        ),
        (CountedTwice(), None),
    ],
    ids=["includes", "one-place-twice", "some-years", "not-known", "not-checked"],
)
def test_the_warning_of_a_version_names_what_is_counted_twice(found, params):
    [warning] = warnings_of([PlacesOverlap(found)], sides=Sides([], {}), fields=_LABELS)

    assert (warning["code"], warning["severity"]) == ("places_or_donors_overlap", "warn")
    assert warning.get("params") == params
    assert not any(ref in warning["detail"] for ref in found.refs)


_EARTH = CoveringAmount(member="Earth", value=100.0, unit="USD", series="dcid:SV")
_YEARS = _in("2019", _WORLD) + _in("2020", _KENYA, ("Earth", 90.0))


@pytest.mark.parametrize(
    ("rows", "steps", "derived", "covering"),
    [
        pytest.param(_THREE, [_sum()], {}, _EARTH, id="sum"),
        pytest.param(
            _THREE,
            [*_KENYA_SUM, *_WORLD_SUM, _plus("t", "ks", "ws")],
            {},
            _EARTH,
            id="sum-of-two-steps",
        ),
        pytest.param(
            _THREE,
            [_plus("t", "c", "d")],
            {"c": ("a", _KENYA_SUM), "d": ("a", _WORLD_SUM)},
            _EARTH,
            id="sum-of-stored-results",
        ),
        pytest.param(
            _YEARS,
            [{**_sum(), "by": [], "period": "all"}],
            {},
            replace(_EARTH, value=90.0),
            id="the-year-of-the-finding",
        ),
        pytest.param(_THREE, [_sum(operation="mean")], {}, None, id="mean"),
        pytest.param(
            _THREE,
            [*_REST, *_NIGERIA_SUM, _plus("t", "rest", "ns")],
            {},
            None,
            id="after-a-difference",
        ),
        pytest.param(
            _in("2020", ("EasternAfrica", 5.0), ("WorldBankLowIncome", 6.0)),
            [_sum()],
            {},
            None,
            id="neither-includes-the-other",
        ),
    ],
)
def test_the_figure_of_the_place_that_includes_the_other_covers_both(
    rows, steps, derived, covering
):
    evaluation = _evaluated(rows, steps=steps, lines=_BY_PLACE, derived=derived)

    found = evaluation.counted_twice.found
    assert found is not None
    assert covering_amount(evaluation.amounts, found) == covering


def test_two_figures_of_the_place_that_includes_the_other_cover_nothing_alone():
    lines = Lines(keys=frozenset({"place", "reporter"}), base=True)
    rows = [
        (place, reporter, "2020", value)
        for reporter in ("country/USA", "country/GBR")
        for place, value in (_KENYA, _WORLD)
    ]

    evaluation = _evaluated(cast(Any, rows), steps=[_sum()], lines=lines)

    found = evaluation.counted_twice.found
    assert found is not None
    assert covering_amount(evaluation.amounts, found) is None


@pytest.mark.parametrize(
    ("cell", "basis", "unit", "figure"),
    [
        (
            UnitRequest(currency="USD", prices="constant", base_year=2023),
            None,
            "Constant 2023 US dollars",
            "US$127 million (constant 2023 prices)",
        ),
        (
            "USDollar",
            NativeBasis("current"),
            "Current US dollars",
            "US$127 million (current prices)",
        ),
        ("Tonnes", None, "Tonnes", "127 million tonnes"),
        (None, None, None, "127 million"),
    ],
    ids=["converted", "native", "no-money", "no-unit"],
)
def test_the_warning_states_the_figure_that_covers_both(cell, basis, unit, figure):
    found = CountedTwice(refs=("Earth", "country/KEN"), member="country/KEN", period="2020")
    covering = CoveringAmount(member="Earth", value=127e6, unit=cell, series="dcid:SV")

    [plain] = warnings_of([PlacesOverlap(found)], sides=Sides([], {}), fields=_LABELS)
    [warning] = warnings_of(
        [PlacesOverlap(found, covering, basis)], sides=Sides([], {}), fields=_LABELS
    )

    stated = {"member": plain["params"]["members"][0], "value": 127e6}
    assert warning["params"]["covering"] == stated | ({} if unit is None else {"unit": unit})
    own = f"{stated['member']['label']}'s own figure for 2020, {figure}, covers both."
    assert warning["detail"] == f"{own} {plain['detail']}"


class _Slow:
    """An enrichment whose reads take 60 seconds each of `clock`, and fail where told to."""

    def __init__(self, clock: list[float], error: Exception | None = None) -> None:
        self.clock, self.error, self.asked = clock, error, list[float | None]()

    def lookup(self, refs: Any, *, deadline: float | None) -> dict[str, dict[str, str]]:
        self.asked.append(deadline)
        self.clock[0] += 60
        if self.error is not None:
            raise self.error
        return {}


def test_a_builds_reads_have_the_time_of_the_build_and_take_none_of_the_check(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(counted_twice, "monotonic", lambda: clock[0])
    slow = _Slow(clock)
    reads = counted_twice.BuildReads(enrichment=cast(Any, slow), deadline=1000.0)

    reads.lookup(["geoId/06"])
    reads.lookup(["geoId/48"])

    assert (slow.asked, reads.spent()) == ([1000.0, 1000.0], False)
    clock[0] += counted_twice.CHECK_BUDGET_S
    assert reads.spent()


@pytest.mark.parametrize(
    "error",
    [
        GraphReadError("the graph answered 503"),
        GraphCapExceededError("too big", cap_kind="bytes", observed=10, cap=1),
    ],
    ids=["upstream", "past-the-cap"],
)
def test_a_builds_reads_keep_the_first_that_fails_and_read_no_more(error):
    slow = _Slow([0.0], error)
    reads = counted_twice.BuildReads(enrichment=cast(Any, slow))

    for _ in range(2):
        with pytest.raises(GraphReadError):
            reads.lookup(["geoId/06"])

    assert isinstance(reads.unread, GraphReadError)
    assert len(slow.asked) == 1
