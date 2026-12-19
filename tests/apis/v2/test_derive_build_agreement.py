"""Route 5 refuses a derive exactly when every build of it refuses, whatever the data: each
step shape gets route 5's verdict (`derive._check_steps`) beside the build's, from its compiler
and engine (`tree.derived_request`, `compute_analysis`) over frames stated by hand. A shape
route 5 stores computes, or meets a refusal that depends on the data, as a `join` keyed beyond
`by` over an input whose extra key holds two members."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.v2 import derive
from dfo_apis.v2.problems import ProblemError
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.analysis.builds.test_tree import _Frames

_VERSIONS = {
    name: InputVersion(dataset_id=f"spec_{letter * 32}", version_id=f"cv_{letter * 32}")
    for name, letter in (("a", "a"), ("b", "b"), ("s", "c"), ("t", "d"))
}
_BY_RECIPIENT = Lines(keys=frozenset({"recipient"}), base=True)
_BY_RECIPIENT_AND_SECTOR = Lines(keys=frozenset({"recipient", "sector"}), base=True)
_LINES = {
    "a": _BY_RECIPIENT,
    "b": _BY_RECIPIENT,
    "s": _BY_RECIPIENT_AND_SECTOR,
    "t": _BY_RECIPIENT_AND_SECTOR,
}
_RECIPIENTS = ("country/KEN", "country/UGA")


def _flat(stat_var: str, years: range) -> object:
    return frame_of_rows(
        ("stat_var", "recipient", "time_period", "value", "unit"),
        [(stat_var, code, str(year), float(year), "USD") for code in _RECIPIENTS for year in years],
    )


def _by_sector(stat_var: str, sectors: tuple[str, ...]) -> object:
    return frame_of_rows(
        ("stat_var", "recipient", "sector", "time_period", "value", "unit"),
        [
            (stat_var, code, sector, str(year), 1.0, "USD")
            for code in _RECIPIENTS
            for sector in sectors
            for year in range(2016, 2021)
        ],
    )


_FRAMES = {
    _VERSIONS["a"].version_id: _flat("dcid:A", range(2016, 2024)),
    _VERSIONS["b"].version_id: _flat("dcid:B", range(2016, 2021)),
    _VERSIONS["s"].version_id: _by_sector("dcid:S", ("sector/110", "sector/120")),
    _VERSIONS["t"].version_id: _by_sector("dcid:T", ("sector/110",)),
}


@pytest.fixture(autouse=True)
def _v2_identity(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("DFO_V2_IDENTITY", "true")
    identity_runtime.mint_version.cache_clear()
    yield
    identity_runtime.mint_version.cache_clear()


def _rank(period: object) -> dict:
    return {"as": "r", "op": "rank", "input": "a", "by": "value", "period": period}


def _filter(where: dict) -> dict:
    return {"as": "f", "op": "filter", "input": "a", "where": where}


def _join(left: str, right: str) -> dict:
    return {"as": "j", "op": "join", "input": left, "of": right, "by": "recipient"}


# Each shape: its steps, the pointer route 5 refuses them at (`None` where it stores them), and,
# for a shape route 5 stores, the engine code its build refuses with (`None` where it computes).
# The build refuses every shape route 5 refuses.
_SHAPES = [
    pytest.param([_rank({"last": 3})], None, None, id="rank-last-3"),
    pytest.param(
        [_rank({"last": 20000})], "/derive/steps/0/period", None, id="rank-last-past-bound"
    ),
    pytest.param(
        [_rank({"latest": -20000})], "/derive/steps/0/period", None, id="latest-past-bound"
    ),
    pytest.param(
        [_filter({"column": "recipient", "in": ["country/KEN"]})], None, None, id="filter-role-in"
    ),
    pytest.param(
        [_filter({"column": "recipient", "comparison": "=", "value": "country/KEN"})],
        "/derive/steps/0/where",
        None,
        id="filter-role-compared",
    ),
    pytest.param(
        [_filter({"column": "period", "comparison": ">=", "value": "2018-01-01/2019-01-01x"})],
        "/derive/steps/0/where",
        None,
        id="filter-period-string-past-bound",
    ),
    pytest.param(
        [_filter({"column": "recipient", "in": ["x" * 501]})],
        "/derive/steps/0/where",
        None,
        id="filter-code-past-bound",
    ),
    pytest.param(
        [_filter({"column": "period", "comparison": ">=", "value": 2018})],
        None,
        None,
        id="filter-period-year",
    ),
    pytest.param(
        [_filter({"column": "period", "comparison": ">=", "value": 15})],
        "/derive/steps/0/where",
        None,
        id="filter-period-not-a-year",
    ),
    pytest.param(
        [_filter({"column": "period", "comparison": "<", "value": 2018.5})],
        None,
        None,
        id="filter-period-fraction-as-its-whole-year",
    ),
    pytest.param(
        [_filter({"column": "value", "comparison": ">", "value": 2000})],
        None,
        None,
        id="filter-value",
    ),
    pytest.param(
        [_filter({"column": "value", "comparison": ">", "value": "2000"})],
        "/derive/steps/0/where",
        None,
        id="filter-value-text",
    ),
    pytest.param([_join("a", "b")], None, None, id="join-by-every-key"),
    pytest.param([_join("t", "b")], None, None, id="join-key-beyond-by-one-member"),
    pytest.param([_join("s", "b")], None, "role_ambiguous", id="join-key-beyond-by-two-members"),
    pytest.param([_join("a", "a")], "/derive/steps/0/of", None, id="join-with-itself"),
]


def _route_5(steps: list[dict]) -> tuple[ProblemError | None, dict]:
    definition = {
        "identity_version": 2,
        "inputs": {name: version.dataset_id for name, version in _VERSIONS.items()},
        "steps": steps,
    }
    try:
        _, canonical = derive._canonical(definition, pointer="/derive")
    except ProblemError as problem:
        # The build reads the definition as posted, with the defaults canonical form adds.
        for step in steps:
            if step["op"] == "rank":
                step.setdefault("order", "desc")
                step.setdefault("limit", 10)
        return problem, definition
    document = json.loads(canonical)
    try:
        derive._check_steps(
            document,
            _LINES,
            posted=steps,
            pointer="/derive",
            restored=False,
            rollup_roles=frozenset,
        )
    except ProblemError as problem:
        return problem, document
    return None, document


def _build(document: dict) -> AnalysisRefused | None:
    try:
        request = derived_request(document, versions=_VERSIONS, lines=_LINES)
        compute_analysis(request, source=_Frames(_FRAMES))
    except AnalysisRefused as refused:
        return refused
    return None


@pytest.mark.parametrize(("steps", "pointer", "build_refusal"), _SHAPES)
def test_route_5_refuses_a_derive_exactly_when_every_build_of_it_refuses(
    steps, pointer, build_refusal
):
    problem, document = _route_5(steps)
    refused = _build(document)

    assert (None if problem is None else problem.pointer) == pointer
    if problem is not None:
        assert refused is not None
    else:
        assert (None if refused is None else refused.code.value) == build_refusal
