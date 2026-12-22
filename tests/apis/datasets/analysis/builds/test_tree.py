"""The derived build's analysis request (`tree.derived_request`) computed by the engine over
frames stated by hand."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.analysis.builds.build import StoredVersions, grouped_frame
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.analysis.runner.requests import (
    DatasetRoot,
    LocatedRoot,
    ResolvedRoot,
    SpecRoot,
)
from dfo_apis.datasets.runtime.config import (
    ARROW_FOLD_BYTES_PER_GROUP,
    ARROW_FOLD_BYTES_PER_ROW,
)
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.frames.test_groupby import _profile

_COLUMNS = ("stat_var", "recipient", "time_period", "value", "unit")
_A = InputVersion(dataset_id="spec_" + "a" * 32, version_id="cv_" + "a" * 32)
_B = InputVersion(dataset_id="spec_" + "b" * 32, version_id="cv_" + "b" * 32)
_BY_RECIPIENT = Lines(keys=frozenset({"recipient"}), base=True)


def _frame(rows: Sequence[tuple[str, str, float]]) -> Frame:
    return frame_of_rows(
        _COLUMNS, [("dcid:SV", recipient, year, value, "USD") for recipient, year, value in rows]
    )


@dataclass
class _Frames:
    """`RootSource` over frames by version id."""

    frames: Mapping[str, Frame]
    reads: list[str] = field(default_factory=list)

    @property
    def code_index(self) -> None:
        return None

    def resolve(self, root: SpecRoot | DatasetRoot, **_: object) -> ResolvedRoot:
        assert isinstance(root, DatasetRoot)
        pair = FrameRef(spec_id=root.spec_id, content_version=root.content_version)
        record = {
            "schema_version": 1,
            "frame": pair.model_dump(),
            "dataset": pair.model_dump(),
            "options": {},
        }
        return ResolvedRoot(frame=pair, dataset=pair, record=record, rendering={}, source=None)

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        return LocatedRoot.of(root)

    def read(self, root: LocatedRoot) -> Frame:
        self.reads.append(root.dataset.content_version)
        return self.frames[root.dataset.content_version]

    def recipe(self, **_: object) -> None:
        return None


def _computed(
    steps: list[dict],
    frames: Mapping[str, Frame],
    *,
    lines: Mapping[str, Lines] | None = None,
    growth_from: Mapping[str, str] | None = None,
) -> list[dict]:
    definition = {
        "identity_version": 2,
        "inputs": {"a": _A.dataset_id, "b": _B.dataset_id},
        "steps": steps,
    }
    request = derived_request(
        definition,
        versions={"a": _A, "b": _B},
        lines=lines or {"a": _BY_RECIPIENT, "b": _BY_RECIPIENT},
        growth_from=growth_from,
    )
    computed = compute_analysis(request, source=_Frames(frames))
    return computed.evaluation.frame.table.to_pylist()


def _cells(rows: list[dict], *columns: str) -> list[tuple]:
    return sorted(tuple(row.get(column) for column in columns) for row in rows)


_KEN_UGA = {
    _A.version_id: _frame(
        [("country/KEN", "2020", 10.0), ("country/UGA", "2020", 30.0), ("country/KEN", "2019", 4.0)]
    ),
    _B.version_id: _frame([("country/KEN", "2020", 3.0), ("country/UGA", "2020", 5.0)]),
}


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("difference", [("country/KEN", 7.0), ("country/UGA", 25.0)]),
        ("sum", [("country/KEN", 13.0), ("country/UGA", 35.0)]),
    ],
)
def test_compare_gives_input_less_of_per_shared_key(operation, expected):
    step = {"as": "c", "op": "compare", "input": "a", "of": "b", "operation": operation}

    rows = _computed([step], _KEN_UGA)

    assert _cells(rows, "recipient", "value") == expected


def _rank(period: object, limit: int) -> dict:
    return {
        "as": "r",
        "op": "rank",
        "input": "a",
        "by": "value",
        "order": "desc",
        "limit": limit,
        "period": period,
    }


def test_rank_at_one_period_reads_that_period_alone():
    rows = _computed([_rank("latest", 1)], _KEN_UGA)

    assert _cells(rows, "recipient", "time_period", "value") == [("country/UGA", "2020", 30.0)]


def test_rank_over_the_last_periods_sums_each_member():
    frames = {
        _A.version_id: _frame(
            [
                ("country/KEN", "2019", 25.0),
                ("country/KEN", "2020", 10.0),
                ("country/UGA", "2019", 1.0),
                ("country/UGA", "2020", 30.0),
            ]
        ),
        _B.version_id: _frame([]),
    }

    rows = _computed([_rank({"last": 2}, 1)], frames)

    assert _cells(rows, "recipient", "value") == [("country/KEN", 35.0)]


def test_rank_keeps_every_member_tied_at_the_limit():
    frames = {
        _A.version_id: _frame(
            [
                ("country/KEN", "2020", 30.0),
                ("country/UGA", "2020", 30.0),
                ("country/TZA", "2020", 10.0),
            ]
        ),
        _B.version_id: _frame([]),
    }

    rows = _computed([_rank("latest", 1)], frames)

    assert _cells(rows, "recipient") == [("country/KEN",), ("country/UGA",)]


def test_growth_with_no_from_starts_at_the_period_the_build_chose():
    step = {
        "as": "g",
        "op": "growth",
        "input": "a",
        "operation": "difference",
        "period": {"to": "latest"},
    }

    rows = _computed([step], _KEN_UGA, growth_from={"g": "2019"})

    assert _cells(rows, "recipient", "value") == [("country/KEN", 6.0)]


@pytest.mark.parametrize(
    "period",
    [{"from": 2015, "to": 2022}, {"from": {"latest": -7}, "to": "latest"}],
    ids=["years", "relative"],
)
def test_rank_of_a_growth_ranks_each_members_whole_span(period):
    frames = {
        _A.version_id: _frame(
            [
                ("country/KEN", "2015", 4.0),
                ("country/KEN", "2022", 10.0),
                ("country/UGA", "2015", 40.0),
                ("country/UGA", "2022", 30.0),
                ("country/TZA", "2015", 1.0),
                ("country/TZA", "2022", 20.0),
            ]
        ),
        _B.version_id: _frame([]),
    }
    grown = {"as": "g", "op": "growth", "input": "a", "operation": "difference", "period": period}
    ranked = {**_rank("latest", 2), "input": "g"}

    rows = _computed([grown, ranked], frames)

    assert _cells(rows, "recipient", "time_period", "value") == [
        ("country/KEN", "2015/2022", 6.0),
        ("country/TZA", "2015/2022", 19.0),
    ]


@pytest.mark.parametrize(
    "period",
    [{"from": 2019, "to": 2022}, {"from": {"latest": -3}, "to": "latest"}],
    ids=["years", "relative"],
)
def test_a_relative_period_anchors_over_the_annual_inputs_beside_a_span(period):
    # `a` is a span, each line one row over the whole span; `b` is annual, and its growth's
    # relative period counts from `b`'s latest period alone.
    frames = {
        _A.version_id: _frame(
            [("country/KEN", "2019/2022", 6.0), ("country/UGA", "2019/2022", -10.0)]
        ),
        _B.version_id: _frame(
            [
                (recipient, str(year), float(year - 2000 + shift))
                for shift, recipient in enumerate(["country/KEN", "country/UGA"])
                for year in range(2017, 2023)
            ]
        ),
    }
    grown = {"as": "g", "op": "growth", "input": "b", "operation": "difference", "period": period}
    compared = {"as": "c", "op": "compare", "input": "g", "of": "a", "operation": "difference"}
    span = Lines(keys=frozenset({"recipient"}), kind="span")

    rows = _computed([grown, compared], frames, lines={"a": span, "b": _BY_RECIPIENT})

    assert _cells(rows, "recipient", "time_period", "value") == [
        ("country/KEN", "2019/2022", -3.0),
        ("country/UGA", "2019/2022", 13.0),
    ]


def test_an_annual_input_beside_a_rolling_step_builds():
    # A latest-period rank of `b`, compared with `a`, which no rolling step reads. The engine
    # counts a population over `b` alone, so the anchor is `b`'s latest period.
    annual = _frame(
        [
            (recipient, str(year), float(year - 2000 + shift))
            for shift, recipient in enumerate(["country/KEN", "country/UGA"])
            for year in range(2017, 2023)
        ]
    )
    ranked = {"as": "r", "op": "rank", "input": "b", "by": "value", "limit": 5}
    ranked |= {"order": "desc", "period": "latest"}
    compared = {"as": "c", "op": "compare", "input": "r", "of": "a", "operation": "difference"}

    rows = _computed([ranked, compared], {_A.version_id: annual, _B.version_id: annual})

    assert _cells(rows, "recipient", "time_period", "value") == [
        ("country/KEN", "2022", 0.0),
        ("country/UGA", "2022", 0.0),
    ]


@pytest.mark.parametrize(
    ("match", "expected"),
    [
        ("keyed", [("country/KEN", 10 / 3), ("country/UGA", 30 / 5)]),
        ("pooled", [("country/KEN", 10 / 8), ("country/UGA", 30 / 8)]),
    ],
)
def test_share_by_a_column_divides_by_its_match(match, expected):
    frames = {
        _A.version_id: _frame([("country/KEN", "2020", 10.0), ("country/UGA", "2020", 30.0)]),
        _B.version_id: _KEN_UGA[_B.version_id],
    }
    step = {
        "as": "s",
        "op": "share",
        "input": "a",
        "of": "b",
        "operation": "quotient",
        "by": "recipient",
        "match": match,
    }

    rows = _computed([step], frames)

    assert [
        (cell, pytest.approx(value)) for cell, value in _cells(rows, "recipient", "value")
    ] == expected


def test_aggregate_sums_over_the_columns_its_by_leaves_out():
    step = {"as": "t", "op": "aggregate", "input": "a", "by": [], "operation": "sum"}

    rows = _computed([step], _KEN_UGA)

    assert _cells(rows, "time_period", "value") == [("2019", 4.0), ("2020", 40.0)]


class _Stored(StoredVersions):
    """`StoredVersions` over frames by version id, with no store."""

    def __init__(
        self,
        frames: Mapping[str, Frame],
        index,
        rows: Mapping[str, int] | None = None,
        manifest: Mapping[str, object] | None = None,
        inputs: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(
            store=None,  # ty: ignore[invalid-argument-type]
            reads={},
            enrichment=None,  # ty: ignore[invalid-argument-type]
            groupby_index=index,
        )
        self.frames = frames
        self.recorded = rows or {}
        self.manifest = manifest
        self.inputs = inputs or {}

    def version(self, version_id: str):
        # A stored version's facts record its rows, which price its read: the frame's, or
        # those `rows` states. Its manifest, `None` as a derived version's, may bound the
        # groups a sum of it keeps.
        rows = self.recorded.get(version_id, self.frames[version_id].num_rows)
        return SimpleNamespace(
            dataset_id=_A.dataset_id,
            version_id=version_id,
            facts={"coverage": {"rows": rows}},
            inputs=self.inputs,
            manifest=self.manifest,
        )

    def stored_frame(self, version) -> Frame:
        return self.frames[version.version_id]


@pytest.mark.parametrize("level", [0, 1, None], ids=["level-0", "level-1", "slot"])
def test_an_aggregate_by_level_gives_the_rows_of_v1s_groupby_with_that_level(level):
    from tests.apis.datasets.frames import test_groupby_codes_refusal_order as fixture

    index = fixture._index(extra=(), bare=False, absent_zero=False)
    # One provider and one recipient, which the derived aggregate sums away and v1 keeps.
    rows = [
        row
        for row in fixture._base().rows.values()
        if (row["financingProvider"], row["financingRecipient"]) == ("country/FRA", "country/KEN")
    ]
    frame = Frame.build(role_keys=fixture._ROLES, rows=rows)
    groupby = {"by": ["crsPurpose", "time_period"], "op": "sum"}
    if level is not None:
        groupby["levels"] = {"crsPurpose": level}
    v1 = grouped_frame(frame, groupby=groupby, code_index=index, subject_id=_A.dataset_id)
    step = {
        "as": "t",
        "op": "aggregate",
        "input": "a",
        "by": ["crsPurpose"] if level is None else [{"role": "crsPurpose", "level": level}],
        "operation": "sum",
    }
    definition = {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": [step]}
    lines = {"a": Lines(keys=frozenset({"crsPurpose"}), slots=frozenset({"crsPurpose"}), base=True)}

    request = derived_request(definition, versions={"a": _A}, lines=lines)
    derived = compute_analysis(request, source=_Stored({_A.version_id: frame}, index))

    wanted = ("stat_var_crsPurpose", "time_period", "value")
    v1_rows = _cells(v1.table.to_pylist(), *wanted)
    assert len(v1_rows) > 1
    assert _cells(derived.evaluation.frame.table.to_pylist(), *wanted) == v1_rows


def _summed_by_level_and_slot() -> tuple[dict, Frame, object]:
    """A definition that reads one version through two groupbys, a level's and a slot's, its
    frame and the code index they sum by."""
    from tests.apis.datasets.frames import test_groupby_codes_refusal_order as fixture

    index = fixture._index(extra=(), bare=False, absent_zero=False)
    rows = [
        row
        for row in fixture._base().rows.values()
        if (row["financingProvider"], row["financingRecipient"]) == ("country/FRA", "country/KEN")
    ]
    frame = Frame.build(role_keys=fixture._ROLES, rows=rows)
    steps = [
        {
            "as": "t",
            "op": "aggregate",
            "input": "a",
            "by": [{"role": "crsPurpose", "level": 0}],
            "operation": "sum",
        },
        {"as": "c", "op": "compare", "input": "t", "of": "b", "operation": "sum"},
    ]
    definition = {
        "identity_version": 2,
        "inputs": {"a": _A.dataset_id, "b": _A.dataset_id},
        "steps": steps,
    }
    return definition, frame, index


_SLOTTED = Lines(keys=frozenset({"crsPurpose"}), slots=frozenset({"crsPurpose"}), base=True)


@pytest.mark.parametrize(
    "case",
    ["two-inputs-of-1.2m", "one-input-of-1.5m-named-twice", "one-input-of-1.5m-summed-twice"],
)
def test_inputs_recording_more_rows_together_than_the_root_cap_still_compute(case):
    """The rows the input versions record price their reads and leave the row cap to the rows
    read, which these frames keep under it, as a derive computed before it priced them."""
    compare = {"as": "c", "op": "compare", "input": "a", "of": "b", "operation": "sum"}
    if case == "two-inputs-of-1.2m":
        definition = {
            "identity_version": 2,
            "inputs": {"a": _A.dataset_id, "b": _B.dataset_id},
            "steps": [compare],
        }
        versions, lines = {"a": _A, "b": _B}, {"a": _BY_RECIPIENT, "b": _BY_RECIPIENT}
        source = _Stored(_KEN_UGA, None, rows={_A.version_id: 1_200_000, _B.version_id: 1_200_000})
    elif case == "one-input-of-1.5m-named-twice":
        definition = {
            "identity_version": 2,
            "inputs": {"a": _A.dataset_id, "b": _A.dataset_id},
            "steps": [compare],
        }
        versions, lines = {"a": _A, "b": _A}, {"a": _BY_RECIPIENT, "b": _BY_RECIPIENT}
        source = _Stored(_KEN_UGA, None, rows={_A.version_id: 1_500_000})
    else:
        definition, frame, index = _summed_by_level_and_slot()
        versions, lines = {"a": _A, "b": _A}, {"a": _SLOTTED, "b": _SLOTTED}
        source = _Stored({_A.version_id: frame}, index, rows={_A.version_id: 1_500_000})
    request = derived_request(definition, versions=versions, lines=lines)

    computed = compute_analysis(request, source=source)

    assert computed.evaluation.frame.num_rows > 0


@pytest.mark.parametrize("recorded", [None, "profiled", "derived"])
def test_a_grouped_root_is_priced_as_a_fold(recorded: str | None):
    """Each root read through a groupby folds every recorded row before the first engine
    step, so its read is priced with a fold's bytes a row and a group's bytes for each group
    its version's stored profile bounds (`recorded_fold_groups`), one a row where the
    records bound none: a version with no manifest, or a derived one, which names the versions
    it read, whatever manifest it carries. The run's permit holds them."""
    rows = 100_000
    definition, frame, index = _summed_by_level_and_slot()
    manifest = (
        None
        if recorded is None
        else {
            "output_profile": _profile(within=False).to_json(),
            "trace": {"resolved_stat_vars": []},
        }
    )
    inputs = {"a": "cv_" + "f" * 32} if recorded == "derived" else None
    located: list[LocatedRoot] = []

    class Recording(_Stored):
        def locate(self, root: ResolvedRoot) -> LocatedRoot:
            located.append(super().locate(root))
            return located[-1]

    source = Recording(
        {_A.version_id: frame}, index, rows={_A.version_id: rows}, manifest=manifest, inputs=inputs
    )
    request = derived_request(
        definition, versions={"a": _A, "b": _A}, lines={"a": _SLOTTED, "b": _SLOTTED}
    )
    held: list[Price] = []

    def permit(price: Price) -> nullcontext[None]:
        held.append(price)
        return nullcontext()

    compute_analysis(request, source=source, permit=permit)

    # The profile's 2 StatVars, 3 providers, 4 recipients and 5 periods bound 120 groups.
    groups = 120 if recorded == "profiled" else rows
    fold = rows * ARROW_FOLD_BYTES_PER_ROW + groups * ARROW_FOLD_BYTES_PER_GROUP
    assert [root.rendering.get("groupby") is not None for root in located] == [True, True]
    assert [root.read_bytes for root in located] == [
        pricing.root_read_bytes(None, rows=rows) + fold
    ] * 2
    (price,) = held
    assert price.bytes > sum(root.read_bytes or 0 for root in located)
