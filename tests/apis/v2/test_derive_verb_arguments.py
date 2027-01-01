"""A recorded call of a version 1 verb and the route 5 body that computes the same figures. Each
row gives the verb and arguments a client sent, the derive steps that stand for them, and both
are computed by the engine over the same frames, whose providers are the recorded `donor`
column under the name a dataset gives it: the call as one node over its inputs, the steps
as route 5 stores them and the derived build compiles them."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.vocabulary.place_type import PARTY_ROLES, kind_column
from dfo_apis.datasets.analysis.builds.plan import CalculationPlan, compute_plan
from dfo_apis.datasets.analysis.builds.tree import InputVersion, calculation_plan
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.analysis.runner.requests import AnalysisRequest
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.v2 import derive
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.analysis.builds.test_tree import _Frames
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_VERSIONS = {
    name: InputVersion(dataset_id=f"spec_{letter * 32}", version_id=f"cv_{letter * 32}")
    for name, letter in (("a", "a"), ("b", "b"))
}
# The word a derive names each recorded role column by.
_WORDS = {
    "financingProvider": "provider",
    "financingRecipient": "recipient",
    "observationAbout": "place",
    "reporter": "reporter",
}
_MEMBERS = {
    # Kenya is a recipient too, so a call can match providers with recipients.
    "financingProvider": ("country/USA", "country/GBR", "country/KEN"),
    "financingRecipient": ("country/KEN", "country/UGA"),
    "observationAbout": ("country/KEN", "country/UGA"),
    "reporter": ("KEN", "USA", "GBR"),
}


@pytest.fixture(autouse=True)
def _v2_identity(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("DFO_V2_IDENTITY", "true")
    identity_runtime.opens_new_definitions.cache_clear()
    yield
    identity_runtime.opens_new_definitions.cache_clear()


def _frame(roles: tuple[str, ...], *, seed: int) -> object:
    """A row a year from 2013 to 2022 for each combination of the members of `roles`, no two
    alike."""
    lines: list[tuple[str, ...]] = [()]
    for role in roles:
        lines = [(*line, member) for line in lines for member in _MEMBERS[role]]
    kinds = tuple(kind_column(role) for role in roles if role in PARTY_ROLES)
    parties = ("party",) * len(kinds)
    return frame_of_rows(
        ("stat_var", *roles, *kinds, "time_period", "value", "unit"),
        [
            (
                f"dcid:SV{seed}",
                *line,
                *parties,
                str(year),
                float(seed * (n + 1) * (year - 2010) ** 2 + n),
                "USD",
            )
            for n, line in enumerate(lines)
            for year in range(2013, 2023)
        ],
    )


def _only(name: str, source: str, column: str, code: str, by: str = "period") -> list[dict]:
    """The steps that give `source`'s rows of the one member `code` of `column`, by `by`, as the
    step `name`: what a version 1 entity binding does inside its verb."""
    kept = {"column": column, "in": [code]}
    return [
        {"as": f"{name}_rows", "op": "filter", "input": source, "where": kept},
        {"as": name, "op": "aggregate", "input": f"{name}_rows", "by": by},
    ]


def _total(name: str, source: str) -> dict:
    return {"as": name, "op": "aggregate", "input": source, "by": "period"}


def _rank(source: str, **step: object) -> dict:
    return {"as": "s", "op": "rank", "input": source, "by": "value", **step}


def _renamed(verb: str, arguments: dict, left: str, right: str, name: str, **step: str) -> object:
    """A call whose inputs name the matched column `left` and `right`, and its one step."""
    by = {_WORDS[left]: _WORDS[right]}
    return pytest.param(
        {"a": (left,), "b": (right,)},
        verb,
        arguments,
        [{"as": "s", "input": "a", "of": "b", "by": by, **step}],
        id=name,
    )


# The role columns of each input, the verb, its recorded arguments, and the steps.
_CALLS = [
    pytest.param(
        {"a": ("financingProvider", "financingRecipient")},
        "rank",
        {
            "rank_by": ["financingProvider", "financingRecipient"],
            "window_start": "2020",
            "window_end": "2020",
            "per_period": True,
            "limit": 1,
        },
        [
            {
                "as": "y",
                "op": "filter",
                "input": "a",
                "where": {"column": "period", "comparison": "=", "value": 2020},
            },
            _rank("y", period="all", per_period=True, limit=1),
        ],
        id="rank-each-year-of-one",
    ),
    pytest.param(
        {"a": ("financingProvider", "financingRecipient")},
        "rank",
        {"rank_by": ["financingProvider"], "aggregation": "mean", "limit": 1},
        [
            {
                "as": "m",
                "op": "aggregate",
                "input": "a",
                "by": "provider",
                "operation": "mean",
                "period": "all",
            },
            _rank("m", limit=1),
        ],
        id="rank-by-the-mean-of-one-column",
    ),
    pytest.param(
        {"a": ("reporter",)},
        "aggregate",
        {"aggregation": "sum", "group_by": ["time_period"]},
        [_total("s", "a")],
        id="aggregate-by-period",
    ),
    pytest.param(
        {"a": ("financingProvider", "observationAbout")},
        "aggregate",
        {"aggregation": "sum", "group_by": ["observationAbout", "time_period"]},
        [{"as": "s", "op": "aggregate", "input": "a", "by": "place"}],
        id="aggregate-by-place-and-period",
    ),
    *(
        pytest.param(
            {"a": ("financingProvider", "financingRecipient")},
            "aggregate",
            {"aggregation": operation, "group_by": group_by},
            [
                {
                    "as": "s",
                    "op": "aggregate",
                    "input": "a",
                    "by": [_WORDS[column] for column in group_by],
                    "operation": operation,
                    "period": "all",
                }
            ],
            id=f"aggregate-every-year-{operation}-by-{len(group_by)}",
        )
        for operation in ("sum", "mean", "max", "min")
        for group_by in (["financingProvider"], [])
    ),
    *(
        pytest.param(
            {"a": ("financingProvider", "financingRecipient")},
            "rank",
            {"rank_by": ["financingProvider", "financingRecipient"], **arguments},
            [_rank("a", **step)],
            id=f"rank-{name}",
        )
        for name, arguments, step in (
            ("every-year", {"aggregation": "sum"}, {"period": "all", "limit": "all"}),
            (
                "a-span",
                {"aggregation": "mean", "window_start": "2015", "window_end": "2019"},
                {"period": {"from": 2015, "to": 2019}, "operation": "mean", "limit": "all"},
            ),
            (
                "the-largest-of-the-last-years",
                {
                    "aggregation": "max",
                    "window_start": {"anchor": "latest", "offset": -2},
                    "window_end": {"anchor": "latest", "offset": 0},
                    "limit": 2,
                    "ascending": True,
                },
                {"period": {"last": 3}, "operation": "max", "limit": 2, "order": "asc"},
            ),
            (
                "positions-in-each-year",
                {"per_period": True},
                {"period": "all", "per_period": True, "limit": "all", "output": "position"},
            ),
            (
                "amounts-in-each-year",
                {
                    "per_period": True,
                    "limit": 2,
                    "window_start": "2015",
                    "window_end": {"anchor": "latest", "offset": -1},
                },
                {
                    "period": {"from": 2015, "to": {"latest": -1}},
                    "per_period": True,
                    "limit": 2,
                },
            ),
        )
    ),
    pytest.param(
        {"a": ("financingProvider", "financingRecipient")},
        "rank",
        {
            "rank_by": ["financingProvider"],
            "partition_by": ["financingRecipient"],
            "aggregation": "sum",
            "allow_sparse_breakdowns": True,
            "limit": 1,
        },
        [_rank("a", period="all", partition_by="recipient", allow_sparse=True, limit=1)],
        id="rank-within-each-member",
    ),
    pytest.param(
        {"a": ("financingProvider",)},
        "filter",
        {
            "predicates": [
                {
                    "column": "time_period",
                    "kind": "ordered_threshold",
                    "op": "gte",
                    "value": {"anchor": "latest", "offset": -4},
                }
            ]
        },
        [
            {
                "as": "s",
                "op": "filter",
                "input": "a",
                "where": {"column": "period", "comparison": ">=", "value": {"latest": -4}},
            }
        ],
        id="filter-the-last-years",
    ),
    pytest.param(
        {"a": ("financingProvider",)},
        "compare",
        {
            "left_entity": {"financingProvider": "country/USA"},
            "right_entity": {"financingProvider": "country/GBR"},
        },
        [
            *_only("left", "a", "provider", "country/USA"),
            *_only("right", "a", "provider", "country/GBR"),
            {"as": "s", "op": "compare", "input": "right", "of": "left"},
        ],
        id="compare-two-members",
    ),
    pytest.param(
        {"a": ("financingProvider", "financingRecipient")},
        "compare",
        {
            "left_entity": {"financingProvider": "country/USA"},
            "on": ["financingRecipient"],
            "right_entity": {"financingProvider": "country/GBR"},
        },
        [
            *_only("left", "a", "provider", "country/USA", "recipient"),
            *_only("right", "a", "provider", "country/GBR", "recipient"),
            {"as": "s", "op": "compare", "input": "right", "of": "left"},
        ],
        id="compare-two-members-on-a-column",
    ),
    pytest.param(
        {"a": ("financingProvider",)},
        "sum_of",
        {
            "left_entity": {"financingProvider": "country/USA"},
            "right_entity": {"financingProvider": "country/GBR"},
        },
        [
            *_only("left", "a", "provider", "country/USA"),
            *_only("right", "a", "provider", "country/GBR"),
            {"as": "s", "op": "compare", "input": "left", "of": "right", "operation": "sum"},
        ],
        id="sum-of-two-members",
    ),
    pytest.param(
        {"a": ("reporter",)},
        "filter",
        {
            "predicates": [
                {"column": "value", "kind": "ordered_threshold", "op": "gte", "value": 20}
            ]
        },
        [
            {
                "as": "s",
                "op": "filter",
                "input": "a",
                "where": {"column": "value", "comparison": ">=", "value": 20},
            }
        ],
        id="filter-value",
    ),
    pytest.param(
        {"a": ("financingProvider",)},
        "growth",
        {"entity_by": ["financingProvider"], "window_start": "2020", "window_end": "2021"},
        [
            {
                "as": "s",
                "op": "growth",
                "input": "a",
                "operation": "relative",
                "period": {"from": 2020, "to": 2021},
            }
        ],
        id="growth-by-member",
    ),
    pytest.param(
        {"a": ()},
        "growth",
        {
            "window_start": {"anchor": "latest", "offset": -5},
            "window_end": {"anchor": "latest", "offset": 0},
        },
        [
            {
                "as": "s",
                "op": "growth",
                "input": "a",
                "operation": "relative",
                "period": {"from": {"latest": -5}, "to": "latest"},
            }
        ],
        id="growth-to-the-latest-year",
    ),
    pytest.param(
        {"a": ("reporter",), "b": ("reporter",)},
        "join",
        {"join_keys": ["reporter"]},
        [{"as": "s", "op": "join", "input": "a", "of": "b", "by": "reporter"}],
        id="join",
    ),
    pytest.param(
        {"a": ("financingProvider",)},
        "quotient_of",
        {
            "numerator_entity": {"financingProvider": "country/USA"},
            "denominator_entity": {"financingProvider": "country/GBR"},
        },
        [
            *_only("part", "a", "provider", "country/USA"),
            *_only("whole", "a", "provider", "country/GBR"),
            {"as": "s", "op": "share", "input": "part", "of": "whole", "operation": "quotient"},
        ],
        id="quotient-of-two-members",
    ),
    pytest.param(
        {"a": ("reporter",), "b": ("reporter",)},
        "share_of",
        {"numerator_entity": {"reporter": "KEN"}},
        [
            *_only("part", "a", "reporter", "KEN"),
            {"as": "s", "op": "share", "input": "part", "of": "b"},
        ],
        id="share-of-one-member-in-another-dataset",
    ),
    pytest.param(
        {"a": ("financingRecipient",), "b": ("financingRecipient",)},
        "share_of",
        {"numerator_by": ["financingRecipient"]},
        [
            {
                "as": "s",
                "op": "share",
                "input": "a",
                "of": "b",
                "by": "recipient",
                "match": "pooled",
            }
        ],
        id="share-of-each-member-in-the-total",
    ),
    pytest.param(
        {"a": ("reporter",), "b": ("reporter",)},
        "share_of",
        {},
        [{"as": "s", "op": "share", "input": "a", "of": "b"}],
        id="share-of-totals",
    ),
    _renamed(
        "compare",
        {"on": {"financingRecipient": "observationAbout"}},
        "financingRecipient",
        "observationAbout",
        "compare-recipients-with-places",
        op="compare",
    ),
    _renamed(
        "compare",
        {"on": {"observationAbout": "financingRecipient"}},
        "observationAbout",
        "financingRecipient",
        "compare-places-with-recipients",
        op="compare",
    ),
    _renamed(
        "compare",
        {"on": {"financingRecipient": "financingProvider"}},
        "financingRecipient",
        "financingProvider",
        "compare-recipients-with-providers",
        op="compare",
    ),
    _renamed(
        "sum_of",
        {"on": {"financingRecipient": "observationAbout"}},
        "financingRecipient",
        "observationAbout",
        "sum-of-recipients-and-places",
        op="compare",
        operation="sum",
    ),
    _renamed(
        "sum_of",
        {"on": {"financingProvider": "financingRecipient"}},
        "financingProvider",
        "financingRecipient",
        "sum-of-providers-and-recipients",
        op="compare",
        operation="sum",
    ),
    _renamed(
        "share_of",
        {
            "numerator_by": ["financingRecipient"],
            "denominator_by": {"financingRecipient": "observationAbout"},
        },
        "financingRecipient",
        "observationAbout",
        "share-of-each-recipient-in-its-place",
        op="share",
    ),
    _renamed(
        "quotient_of",
        {
            "numerator_by": ["financingRecipient"],
            "denominator_by": {"financingRecipient": "observationAbout"},
        },
        "financingRecipient",
        "observationAbout",
        "quotient-of-each-recipient-by-its-place",
        op="share",
        operation="quotient",
    ),
]


def _figures(request: AnalysisRequest | CalculationPlan, frames: _Frames) -> list[tuple]:
    """Each row's period, amounts and members, whatever its columns are named."""
    computed = (
        compute_plan(request, source=frames)
        if isinstance(request, CalculationPlan)
        else compute_analysis(request, source=frames)
    )
    rows = computed.evaluation.frame.table.to_pylist()
    figures = []
    for row in rows:
        amounts = [pytest.approx(v) for v in row.values() if isinstance(v, float)]
        members = sorted(str(row[role]) for role in _WORDS if row.get(role))
        figures.append((row["time_period"], members, amounts))
    return sorted(figures, key=lambda figure: figure[:2])


@pytest.mark.parametrize(("roles", "verb", "arguments", "steps"), _CALLS)
def test_a_verb_call_and_its_derive_give_the_same_figures(roles, verb, arguments, steps):
    versions = {name: _VERSIONS[name] for name in roles}
    frames = _Frames(
        {
            versions[name].version_id: _frame(columns, seed=seed)
            for seed, (name, columns) in enumerate(roles.items(), start=2)
        }
    )
    sides = {
        side: {"spec_id": version.dataset_id, "content_version": version.version_id}
        for side, version in zip(("data", "other"), versions.values(), strict=False)
    }
    call = AnalysisRequest.model_validate(
        {"tree": {"verb": verb, "arguments": arguments, "inputs": sides}, "latest": False}
    )
    lines = {
        name: Lines(keys=frozenset(_WORDS[role] for role in columns), base=True)
        for name, columns in roles.items()
    }
    posted = {
        "identity_version": 2,
        "inputs": {name: version.dataset_id for name, version in versions.items()},
        "steps": steps,
    }
    document = json.loads(derive._canonical(posted, pointer="/derive")[1])
    derive._check_steps(
        document,
        lines,
        posted=steps,
        pointer="/derive",
        restored=False,
        code_index=lambda: load_index(INDEX_FIXTURE),
    )

    derived = _figures(calculation_plan(document, versions=versions, lines=lines), frames)

    assert derived
    assert derived == _figures(call, frames)
