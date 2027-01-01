"""A stored result measures what the same steps in one definition do."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.definition.lines import Lines, output_lines
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.builds.plan import compute_plan
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import InputVersion, calculation_plan
from tests.apis.datasets.analysis.builds._inputs import OwnInputs, as_built, no_store
from tests.apis.datasets.analysis.builds.test_ops_decompile import _canonical
from tests.apis.datasets.analysis.builds.test_place_overlaps import _enrichment
from tests.apis.datasets.analysis.builds.test_tree import _counts, _measures_by_place
from tests.apis.datasets.frames.test_groupby import _profile
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.apis.v2.support import facts_of
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

type _Steps = Sequence[Mapping[str, Any]]

_PARTIES = ["provider", "recipient"]
_BASE = Lines(keys=frozenset(_PARTIES), base=True)
_BOTH = ["country/KEN", "country/UGA"]
# Kenya has the large values of one side and Uganda those of the other, so a filter on `value`
# leaves each line one row, and the rows of both sides.
_LEFT, _RIGHT = {"KEN": 100.0, "UGA": 1.0}, {"KEN": 1.0, "UGA": 100.0}


# An id is one digit repeated, and these names are none.
_DIGITS = {"g": "0", "x": "1", "y": "2", "z": "3"}
_NAMES = {digit: name for name, digit in _DIGITS.items()}


def _dataset(name: str) -> str:
    return "spec_" + _DIGITS.get(name, name) * 32


def _version(name: str) -> InputVersion:
    return InputVersion(dataset_id=_dataset(name), version_id="cv_" + _DIGITS.get(name, name) * 32)


def _name(held: str) -> str:
    """The name of the dataset or version `held` is the id of."""
    return _NAMES.get(held[-1], held[-1])


@dataclass(kw_only=True)
class _Datasets(OwnInputs, StoredVersions):
    """`StoredVersions` over `bases` and the results `stored` holds of steps over them, by name."""

    bases_of: Mapping[str, Frame]
    stored: Mapping[str, _Steps] = field(default_factory=dict)
    gone: frozenset[str] = frozenset()
    # The lines of each base.
    lines: Lines = _BASE

    def version(self, version_id: str) -> Any:
        name = _name(version_id)
        if version_id not in self.stored_inputs.versions:
            base = self.bases_of.get(name)
            self.stored_inputs.versions[version_id] = as_built(
                version_stand_in(
                    dataset_id=_dataset(name),
                    version_id=version_id,
                    inputs={}
                    if base is not None
                    else {each: _version(each).version_id for each in self.read_by(name)},
                    resolved_periods=None,
                    manifest=None if base is None else {"trace": _counts([base])},
                    facts=facts_of(),
                ),
                code_index=self.groupby_index,
                known=None if base is not None else self.evaluated_when_stored(name).known,
            )
        return self.stored_inputs.versions[version_id]

    def read_by(self, name: str) -> list[str]:
        return _read(self.stored[name])

    def rows(self, version: Any) -> int:
        return self.stored_frame(version).num_rows

    def _definition(self, dataset_id: str) -> Any:
        name = _name(dataset_id)
        if name in self.gone:
            raise InputUnreadable("gone")
        return self.tree(self.stored[name])[0] if name in self.stored else {}

    def calculation(self, version: Any) -> Any:
        self._definition(version.dataset_id)
        return self.tree(self.stored[_name(version.dataset_id)])

    def tree(self, steps: _Steps) -> tuple[dict[str, Any], dict[str, Lines]]:
        inputs = _read(steps)
        definition = _canonical(
            {
                "identity_version": 2,
                "inputs": {name: _dataset(name) for name in inputs},
                "steps": list(steps),
            }
        )
        return definition, {
            name: output_lines(*self.tree(self.stored[name])) if name in self.stored else self.lines
            for name in inputs
        }

    def stored_frame(self, version: Any) -> Frame:
        name = _name(version.dataset_id)
        if name in self.bases_of:
            return self.bases_of[name]
        return self.evaluated_when_stored(name).frame

    def evaluated_when_stored(self, name: str) -> Evaluation:
        """The run that made the result `name`, whose definitions were all there."""
        source = replace(self, gone=frozenset(), stored_inputs=no_store())
        return source.evaluated(self.stored[name])

    def rows_of_steps(self, steps: _Steps) -> Frame:
        return self.evaluated(steps).frame

    def evaluated(self, steps: _Steps) -> Evaluation:
        definition, lines = self.tree(steps)
        source = self.reading(definition)
        request = calculation_plan(
            definition, versions={name: _version(name) for name in lines}, lines=lines
        )
        return compute_plan(request, source=source, memberships=source.memberships).evaluation


def _read(steps: _Steps) -> list[str]:
    made = {step["as"] for step in steps}
    return sorted({step[side] for step in steps for side in ("input", "of") if side in step} - made)


def _aid(basis: str, times: Mapping[str, float], *purposes: str) -> Frame:
    return _measures_by_place(purposes, dict.fromkeys(times, (basis,)), times=times)


# `a` and `b` are gross and `c` net, each of purposes of its own, `d` to `f` the same amounts
# less, and `g` gross in Kenya and net in Uganda.
_FRAMES = {
    "a": _aid("Gross", _LEFT, "15110", "15130"),
    "b": _aid("Gross", _RIGHT, "16010", "24010"),
    "c": _aid("Net", _RIGHT, "15110", "15130"),
    "d": _aid("Gross", {"KEN": 0.5, "UGA": 0.5}, "15110", "15130"),
    "e": _aid("Gross", {"KEN": 0.5, "UGA": 0.5}, "16010", "24010"),
    "f": _aid("Net", {"KEN": 0.5, "UGA": 0.5}, "15110", "15130"),
    "g": _measures_by_place(["15110", "15130"], {"KEN": ["Gross"], "UGA": ["Net"]}),
}


def _source(*, gone: str = "", lines: Lines = _BASE, **stored: _Steps) -> _Datasets:
    return _Datasets(
        stored_inputs=no_store(),
        reads={},
        enrichment=_enrichment(),
        groupby_index=load_index(INDEX_FIXTURE),
        bases_of=_FRAMES,
        stored=stored,
        gone=frozenset(gone),
        lines=lines,
    )


def _two(name: str, op: str, one: str, other: str, operation: str) -> dict[str, Any]:
    step = {"as": name, "op": op, "input": one, "of": other, "by": _PARTIES, "operation": operation}
    return step | ({"match": "keyed"} if op == "share" else {})


def _less(name: str, one: str, other: str) -> dict[str, Any]:
    return _two(name, "compare", one, other, "difference")


def _share(name: str, one: str, other: str) -> dict[str, Any]:
    return _two(name, "share", one, other, "share")


def _growth(name: str, source: str) -> dict[str, Any]:
    period = {"from": 2019, "to": 2020}
    return {"as": name, "op": "growth", "input": source, "operation": "difference"} | {
        "period": period
    }


def _over(value: float, source: str = "j") -> dict[str, Any]:
    where = {"column": "value", "comparison": ">", "value": value}
    return {"as": "v", "op": "filter", "input": source, "where": where}


def _of(*places: str, source: str) -> dict[str, Any]:
    where = {"column": "recipient", "in": list(places)}
    return {"as": "m", "op": "filter", "input": source, "where": where}


_SELF = {"as": "t", "op": "compare", "input": "v", "of": "v", "operation": "difference"}
_LAST = pytest.mark.parametrize(
    "last", [_SELF, {**_SELF, "operation": "sum"}], ids=["difference", "sum"]
)
_JOIN = {"as": "j", "op": "join", "input": "x", "of": "y", "by": _PARTIES}


# The refusal of rows of two measures where a name says nothing of what it measures.
_APART = RefusalCode.STAT_VAR_UNRESOLVED, "its variables are of two measures", None


def _answer(source: _Datasets, steps: _Steps) -> Any:
    """The rows of `steps`, less the names their sums and steps have and the columns a build does
    not store, or the refusal of them."""
    try:
        rows = source.rows_of_steps(steps).table.to_pylist()
    except AnalysisRefused as refused:
        fix = refused.refusal.fix
        return refused.code, fix.get("reason"), fix.get("two_measures")
    kept = [
        {key: row[key] for key in row if key not in ("stat_var", "unit") and "_party_" not in key}
        for row in rows
    ]
    return sorted(kept, key=lambda row: (row["time_period"], str(row)))


def _renamed(steps: _Steps, names: Mapping[str, str]) -> list[dict[str, Any]]:
    return [
        {**step, **{k: names.get(step[k], step[k]) for k in ("input", "of") if k in step}}
        for step in steps
    ]


def _every_way(sides: _Steps, above: _Steps) -> list[Any]:
    """The answers of `sides`, joined, filtered and read `above`, in one definition, with each side
    stored, with the join stored, and with its filter stored."""
    filtered, last = above[:-1], above[-1:]
    apart = {name: [side] for name, side in zip("xy", sides, strict=False)}
    return [
        _answer(_source(), [*sides, _JOIN, *above]),
        _answer(_source(**apart), [_JOIN, *above]),
        _answer(_source(x=apart["x"]), [*sides[1:], _JOIN, *above]),
        _answer(_source(z=[*sides, _JOIN]), _renamed(above, {"j": "z"})),
        _answer(_source(**apart, z=[_JOIN]), _renamed(above, {"j": "z"})),
        _answer(_source(z=[*sides, _JOIN, *filtered]), _renamed(last, {"v": "z"})),
    ]


@_LAST
@pytest.mark.parametrize(
    ("sides", "over"),
    [
        ([_less("x", "a", "d"), _less("y", "b", "e")], 50),
        ([_share("x", "a", "d"), _share("y", "b", "e")], 1000),
        ([_growth("x", "a"), _growth("y", "b")], 50),
    ],
    ids=["differences", "shares", "growths"],
)
def test_two_results_of_one_measure_are_read_together(sides, over, last):
    inline, *stored = _every_way(sides, [_over(over), last])

    assert isinstance(inline, list), inline
    assert inline
    assert all(each == inline for each in stored)


@_LAST
@pytest.mark.parametrize(
    "sides",
    [
        [_less("x", "a", "d"), _less("y", "c", "f")],
        [_share("x", "a", "d"), _share("y", "c", "f")],
        [_share("x", "a", "d"), _share("y", "b", "f")],
        [_less("x", "a", "d"), _two("y", "compare", "b", "e", "sum")],
        [_growth("x", "a"), {**_growth("y", "b"), "operation": "relative"}],
        [_share("x", "a", "d"), _two("y", "share", "b", "e", "quotient")],
    ],
    ids=[
        *("gross-and-net-differences", "gross-and-net-shares", "shares-of-two-wholes"),
        *("difference-and-sum", "change-and-rate", "share-and-quotient"),
    ],
)
def test_two_results_of_two_measures_are_not_put_into_one_figure(sides, last):
    for answer in _every_way(sides, [_over(0.1), last]):
        assert answer == _APART


@_LAST
def test_a_share_and_an_amount_are_not_put_into_one_figure(last):
    share = _share("x", "a", "d")
    above = [{**_JOIN, "of": "b"}, _over(50), last]

    answers = [
        _answer(_source(), [share, *above]),
        _answer(_source(x=[share]), above),
        _answer(_source(z=[share, above[0]]), _renamed(above[1:], {"j": "z"})),
    ]

    assert answers == [_APART] * 3


def test_a_stored_result_whose_definition_is_gone_is_a_measure_of_its_own():
    stored = {"x": [_less("x", "a", "d")], "y": [_less("y", "b", "e")]}
    above = [_JOIN, _over(50), _SELF]

    assert isinstance(_answer(_source(**stored), above), list)
    assert _answer(_source(**stored, gone="y"), above) == _APART


_STEPS = {
    "growth": {**_growth("t", "m")},
    "sum": {"as": "t", "op": "aggregate", "input": "m", "by": ["provider"], "operation": "sum"}
    | {"allow_sparse": True},
    "rank": {"as": "t", "op": "rank", "input": "m", "by": "value", "limit": 1, "period": 2020},
    "compare": {**_less("t", "m", "d")},
    "share": {**_share("t", "m", "d")},
}


@pytest.mark.parametrize("step", _STEPS.values(), ids=_STEPS)
@pytest.mark.parametrize("places", [_BOTH, _BOTH[:1]], ids=["both", "one"])
def test_a_step_over_a_stored_filter_on_members_reads_its_totals(step, places):
    kept = _of(*places, source="a")
    again = {**_of(*_BOTH, source="y"), "as": "n"}
    [above] = _renamed([step], {"m": "z"})

    inline = _answer(_source(), [kept, step])

    assert isinstance(inline, list), inline
    assert inline
    assert _answer(_source(z=[kept]), [above]) == inline
    # A stored filter over a stored filter has the rows of the same base.
    assert _answer(_source(y=[kept], z=[again]), [above]) == inline


@pytest.mark.parametrize("step", _STEPS.values(), ids=_STEPS)
def test_a_step_over_a_stored_filter_of_two_measures_names_both(step):
    kept = _of(*_BOTH, source="g")
    [above] = _renamed([step], {"m": "z"})

    inline = _answer(_source(), [kept, step])

    assert inline[:2] == _APART[:2]
    assert set(inline[2]["values"]) == {"Gross", "Net"}
    assert _answer(_source(z=[kept]), [above]) == inline


@pytest.mark.parametrize("step", [_STEPS["growth"], _STEPS["sum"]], ids=["growth", "sum"])
def test_a_step_over_a_stored_filter_on_value_reads_no_total(step):
    chosen = {**_over(1.0, source="a"), "as": "m"}
    [above] = _renamed([step], {"m": "z"})

    inline = _answer(_source(), [chosen, step])

    assert inline[0] == RefusalCode.STAT_VAR_UNRESOLVED
    assert _answer(_source(z=[chosen]), [above]) == inline


def test_a_step_over_a_stored_filter_of_a_base_that_keeps_its_codes_reads_each():
    """The filter stored a row for each purpose, which no total may add."""
    codes = frozenset({"crsPurpose"})
    lines = Lines(keys=_BASE.keys | codes, slots=codes, base=True)
    kept = _of(*_BOTH, source="a")
    growth = _growth("t", "m")

    inline = _answer(_source(lines=lines), [kept, growth])
    stored = _answer(_source(lines=lines, z=[kept]), _renamed([growth], {"m": "z"}))

    assert len({row["stat_var_crsPurpose"] for row in inline}) == 2
    assert stored == inline


def test_a_stored_filter_keeps_no_more_groups_than_its_base():
    source = _source(z=[_of(*_BOTH, source="a")], x=[_growth("x", "a")])
    base, kept, grown = (source.version(_version(name).version_id) for name in "azx")
    base.manifest["output_profile"] = _profile(within=True).to_json()
    groupby = {"by": ["time_period"], "op": "sum"}

    bound = source.fold_groups(base, groupby, rows=100_000)

    assert bound is not None
    assert bound < 100_000
    assert source.fold_groups(kept, groupby, rows=100_000) == bound
    assert source.fold_groups(kept, groupby, rows=bound - 1) == bound - 1
    # No record bounds the rows of any other result.
    assert source.fold_groups(grown, groupby, rows=100_000) is None
