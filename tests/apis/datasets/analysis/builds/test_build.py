"""The derived build's facts (`build.derived_facts`) over frames the engine computed, and the
continuations a derived build reads from the versions under its inputs
(`stored_inputs.input_continuations`)."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pyarrow.compute as pc
import pytest

from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES, Checked
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.builds import build
from dfo_apis.datasets.analysis.builds.build import (
    Recorded,
    StoredVersions,
    derived_facts,
    half_start,
    resolution,
)
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.stored_inputs import input_continuations
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.counted_twice import total_members
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.doors.worker.step_refusals import step_refusal_detail
from dfo_apis.datasets.serving.builds.native_units import NativeBasis
from dfo_apis.datasets.serving.operations.amounts_check import AmountsCheck
from dfo_apis.stores.database.stored_facts import BuildFacts
from dfo_apis.stores.database.v2_versions import Lineage, RecordedFile
from dfo_apis.stores.database.version_id import derived_version_id
from dfo_apis.v2.contract import warning_params
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.analysis.builds._inputs import inputs_of, no_store
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _canonical as canonical_definition,
)
from tests.apis.datasets.analysis.builds.test_tree import _Frames
from tests.apis.v2.support import facts_of, schema_errors

_A = InputVersion(dataset_id="spec_" + "a" * 32, version_id="cv_" + "a" * 32)
_COLUMNS = ("stat_var", "recipient", "time_period", "value", "measurementMethod", "unit")
_ESTIMATED = ContinuedSeries(method="Estimated", continues="Reported", provenance=None)
# The files every build writes, whose size and SHA-256 the stored facts record
# (`facts.STORED_FILE_FORMATS`).
_FILES = {
    file_format: RecordedFile(object_name=f"data.{file_format}", bytes=1, sha256="0" * 64)
    for file_format in ("csv", "parquet")
}
# A version's manifest trace that records `_ESTIMATED`.
_TRACE = {
    "facets": [{"axis": "measurementMethod", "ref": "Reported"}],
    "continuations": [{"method": "Estimated"}],
}


def _filtered_frame():
    """The rows a `filter` on the recipient keeps of an input whose Kenya series is reported
    to 2020 and estimated in 2021, as the engine computes them."""
    frame = frame_of_rows(
        _COLUMNS,
        [
            ("dcid:SV", "country/KEN", "2019", 50.0, "Reported", "USD"),
            ("dcid:SV", "country/KEN", "2020", 100.0, "Reported", "USD"),
            ("dcid:SV", "country/KEN", "2021", 130.0, "Estimated", "USD"),
            ("dcid:SV", "country/UGA", "2021", 7.0, "Estimated", "USD"),
        ],
    )
    step = {
        "as": "f",
        "op": "filter",
        "input": "a",
        "where": {"column": "recipient", "in": ["country/KEN"]},
    }
    definition = {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": [step]}
    request = derived_request(
        definition,
        versions={"a": _A},
        lines={"a": Lines(keys=frozenset({"recipient"}), base=True)},
    )
    computed = compute_analysis(request, source=_Frames({_A.version_id: frame}))
    return computed.evaluation.frame


def test_an_estimate_continuation_folds_into_the_series_it_continues():
    frame = _filtered_frame()

    facts = derived_facts(
        lambda: iter([frame]),
        rows_sha256="0" * 64,
        fields={"country/KEN": {"label": "Kenya"}},
        files=_FILES,
        release="r",
        resolved=None,
        build=BuildFacts(),
        continuing=(_ESTIMATED,),
    )

    assert facts["series_total"] == facts["coverage"]["series"] == 1
    # Stored facts carry their format; route 10 renders the inputs from the version row.
    assert facts["facts_format"] == 2
    assert "inputs" not in facts
    (kenya,) = facts["series"]
    assert (kenya["first"], kenya["latest"]) == (
        {"period": "2019", "value": 50.0},
        {"period": "2021", "value": 130.0},
    )
    assert kenya["change_value"] == 80.0


@pytest.mark.parametrize(
    "resolved",
    [
        {"from": {"grown": "2015"}},
        {"period": "2021", "rule": "half1", "left_out": [], "from": {"grown": "2015"}},
    ],
)
def test_the_facts_state_every_resolved_period_with_the_growth_starts(resolved):
    facts = derived_facts(
        lambda: iter([_filtered_frame()]),
        rows_sha256="0" * 64,
        fields={},
        files=_FILES,
        release="r",
        resolved=resolved,
        build=BuildFacts(),
    )

    assert facts["resolved_periods"] == resolved


@pytest.mark.parametrize(
    ("basis", "unit"),
    [
        (NativeBasis("current"), "Current US dollars"),
        (NativeBasis("constant", base_year=2015), "Constant 2015 US dollars"),
        (None, "US dollars"),
    ],
)
def test_the_facts_name_the_unit_with_its_prices(basis, unit):
    facts = derived_facts(
        lambda: iter([_filtered_frame()]),
        rows_sha256="0" * 64,
        fields={},
        files=_FILES,
        release="r",
        resolved=None,
        build=BuildFacts(),
        price_basis={"dcid:SV": basis}.__getitem__,
    )

    assert {each["unit"] for each in facts["series"]} == {unit}


def test_the_continuations_come_from_every_base_version_under_the_inputs():
    versions = {
        "cv_base": Lineage("cv_base", has_manifest=True, trace=_TRACE, inputs={}),
        "cv_plain": Lineage("cv_plain", has_manifest=True, trace={}, inputs={}),
        "cv_bare": Lineage("cv_bare", has_manifest=True, trace=None, inputs={"z": "cv_base"}),
        "cv_derived": Lineage(
            "cv_derived",
            has_manifest=False,
            trace=None,
            inputs={"x": "cv_plain", "y": "cv_base", "w": "cv_bare"},
        ),
    }

    reads: list[list[str]] = []

    def read(ids):
        reads.append(sorted(ids))
        return {version_id: versions[version_id] for version_id in ids if version_id in versions}

    found = input_continuations(["cv_derived", "cv_gone", "cv_base"], read=read)

    assert found == (_ESTIMATED,)
    # One read per depth, each ancestor once.
    assert reads == [["cv_base", "cv_derived", "cv_gone"], ["cv_bare", "cv_plain"]]


_RECORDED = {
    "period": "2020",
    "rule": "half1",
    "left_out": [{"input": "a", "label": "country/UGA"}],
    "from": {"grown": "2017"},
}


def test_a_rebuild_under_a_recorded_period_keeps_its_resolution_and_its_version_id():
    recorded = Recorded.of(
        cast(
            Any,
            SimpleNamespace(
                version_id="cv_" + "b" * 32,
                facts=facts_of(party_totals_left_out=[]),
                resolved_periods=_RECORDED,
            ),
        )
    )
    # A rebuild reads under the recorded period, so its run resolves no latest period.
    rebuilt = resolution(None, recorded=recorded, growth_from=recorded.growth_from, left_out=[])

    assert rebuilt == _RECORDED
    assert derived_version_id(
        dataset_id="spec_" + "a" * 32,
        rows_sha256="0" * 64,
        inputs={"a": "cv_" + "a" * 32},
        resolved_periods=rebuilt,
    ) == derived_version_id(
        dataset_id="spec_" + "a" * 32,
        rows_sha256="0" * 64,
        inputs={"a": "cv_" + "a" * 32},
        resolved_periods=_RECORDED,
    )


def _half_start_by_rows(rows: list[dict], keys: list[str]) -> str | None:
    """`half_start`'s rule over Python rows, the form it had before it counted in Arrow."""
    series: dict[tuple, set[str]] = {}
    for row in rows:
        series.setdefault(tuple(row[key] for key in keys), set()).add(row["time_period"])
    if not series:
        return None
    periods = sorted({period for held in series.values() for period in held})
    need = (len(series) + 1) // 2
    return next(
        period for period in periods if sum(period in held for held in series.values()) >= need
    )


@pytest.mark.parametrize("keys", [["recipient"], ["recipient", "measurementMethod"], []])
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([], id="empty"),
        pytest.param(
            [
                ("country/KEN", "2018", "Reported"),
                ("country/KEN", "2019", "Reported"),
                ("country/UGA", "2019", "Estimated"),
                ("country/TZA", "2020", "Reported"),
                ("country/TZA", "2021", "Reported"),
                ("country/RWA", "2020", "Reported"),
                ("country/RWA", "2021", "Reported"),
                ("country/UGA", "2020", "Estimated"),
                ("country/BDI", "2017", None),
            ],
            id="staggered-with-a-null-key",
        ),
        pytest.param(
            [("country/KEN", "2020", "Reported"), ("country/UGA", "2021", "Reported")],
            id="half-of-two",
        ),
    ],
)
@pytest.mark.parametrize("encoded", [False, True], ids=["plain", "dictionary-periods"])
def test_half_start_counts_in_arrow_as_the_row_rule_does(rows, keys, encoded):
    frame = frame_of_rows(
        _COLUMNS,
        [("dcid:SV", recipient, year, 1.0, method, "USD") for recipient, year, method in rows],
    )
    if encoded:
        table = frame.table
        index = table.schema.get_field_index("time_period")
        periods = pc.dictionary_encode(table.column("time_period"))
        frame = replace(frame, table=table.set_column(index, "time_period", periods))

    assert half_start(frame, keys) == _half_start_by_rows(frame.table.to_pylist(), keys)


def test_half_start_is_none_when_no_period_has_half_the_lines():
    frame = frame_of_rows(
        _COLUMNS,
        [
            ("dcid:SV", recipient, year, 1.0, "Reported", "USD")
            for recipient, year in (
                ("country/KEN", "2019"),
                ("country/UGA", "2020"),
                ("country/TZA", "2021"),
            )
        ],
    )

    assert half_start(frame, ["recipient"]) is None


class _StoredFrame:
    """`StoredVersions` over one stored frame, read as it is."""

    held_bytes = 0

    def __init__(self, frame):
        self.frame = frame

    def version(self, version_id):
        return version_id

    def rows(self, version):
        return self.frame.table.num_rows

    def read_bytes(self, version, *, groupby, rows):
        return 0

    def stored_frame(self, version):
        return self.frame

    def root_frame(self, version, *, groupby):
        assert groupby is None
        return self.frame


@pytest.mark.parametrize(
    ("word", "column"),
    [
        ("recipient", "financingRecipient"),
        ("provider", "financingProvider"),
        ("place", "observationAbout"),
    ],
)
def test_a_default_growth_start_counts_each_line_by_the_frame_column_of_its_role(
    monkeypatch, word, column
):
    # One line holds rows from 1960 and two from 2000, so half the lines first hold a value in
    # 2000. The stored frame names each role by its graph property.
    monkeypatch.setattr(build, "derived_permit", lambda deps: lambda price: nullcontext())
    monkeypatch.setattr(build.pricing, "analysis", lambda **kw: None)
    monkeypatch.setattr(build.pricing, "class_cap", lambda ledger: None)
    rows = [("dcid:SV", "country/AAA", str(year), 1.0) for year in range(1960, 2021, 10)]
    rows += [
        ("dcid:SV", code, str(year), 1.0)
        for code in ("country/BBB", "country/CCC")
        for year in range(2000, 2021, 10)
    ]
    frame = frame_of_rows(("stat_var", column, "time_period", "value"), rows)
    definition = {
        "identity_version": 2,
        "inputs": {"aid": _A.dataset_id},
        "steps": [{"as": "g", "op": "growth", "input": "aid", "period": {"to": "latest"}}],
    }

    start = build._start(
        definition,
        "aid",
        versions={"aid": _A},
        lines={"aid": Lines(keys=frozenset({word}), base=True)},
        source=_StoredFrame(frame),
        deps=SimpleNamespace(materialise_ledger=None),
    )

    assert start == "2000"


def test_a_growth_start_is_priced_for_no_amounts(monkeypatch):
    """The start is one period read from the values, and what they add up is the main run's."""
    prices: list[int] = []

    def permit(price: Any) -> Any:
        prices.append(price.bytes)
        return nullcontext()

    monkeypatch.setattr(build, "derived_permit", lambda deps: permit)
    flows: list[_Row] = [("country/DEU", year, 3.0) for year in ("2019", "2020")]
    summed = _sum("provider", name="s")
    grown = {"as": "g", "op": "growth", "input": "s", "period": {"to": "latest"}}
    definition = {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": [summed, grown]}

    def start() -> str:
        return build._start(
            definition,
            "s",
            versions={"a": _A},
            lines=_lines(_PROVIDER),
            source=flow_source(_PROVIDER, flows).reading(definition),
            deps=cast(Any, SimpleNamespace(materialise_ledger=None)),
        )

    assert start() == "2019"
    monkeypatch.setattr(build.pricing, "AMOUNT_BYTES_PER_ROW", 0)
    start()
    assert prices[0] == prices[1]


_WORDS = {
    "financingExtender": "financingExtender",
    "financingProvider": "provider",
    "financingRecipient": "recipient",
}
type _Row = tuple[str | float, ...]


class _Flows(StoredVersions):
    """`StoredVersions` whose one version holds `flows`, DAC2a rows of the flow roles `roles`, a
    period, a value and, where a row states one, a measurement method."""

    roles: tuple[str, ...]
    flows: list[_Row]
    dataset_id: str

    def version(self, version_id: str) -> Any:
        return SimpleNamespace(
            dataset_id=self.dataset_id,
            version_id=version_id,
            inputs={},
            facts=facts_of(),
            manifest={},
        )

    def rows(self, version: Any) -> int:
        return len(self.flows)

    def stored_frame(self, version: Any) -> Any:
        columns = ("stat_var", *self.roles, "time_period", "value", "measurementMethod")
        rows = [("dcid:SV", *row, *([None] * (len(columns) - 1 - len(row)))) for row in self.flows]
        return frame_of_rows(
            (*columns, "provenance", "unit"),
            [(*row, "provenance/OECDDAC2A", "USD") for row in rows],
        )


def flow_source(
    roles: tuple[str, ...], flows: list[_Row], *, dataset_id: str = _A.dataset_id
) -> _Flows:
    source = _Flows(
        stored_inputs=no_store(),
        reads={},
        enrichment=cast(Any, None),
        groupby_index=current_release().views.code_index,
    )
    # `reading` copies the source by its dataclass fields, which these are not.
    _Flows.roles, _Flows.flows, _Flows.dataset_id = roles, flows, dataset_id
    source.stored_inputs = inputs_of(source)
    return source


def _lines(roles: tuple[str, ...]) -> dict[str, Lines]:
    return {"a": Lines(keys=frozenset(_WORDS[role] for role in roles), base=True)}


def _evaluated(
    roles: tuple[str, ...],
    flows: list[_Row],
    *steps: dict,
    lines: Mapping[str, Lines] | None = None,
) -> tuple[Evaluation, dict[str, Any]]:
    """`steps` over `flows` as a derived build computes them, and their definition."""
    definition = canonical_definition(
        {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": list(steps)}
    )
    request = derived_request(
        definition,
        versions={"a": _A},
        lines=lines or _lines(roles),
    )
    source = flow_source(roles, flows).reading(definition)
    computed = compute_analysis(request, source=source, memberships=source.memberships)
    return computed.evaluation, definition


def _counted_twice(roles: tuple[str, ...], flows: list[_Row], *steps: dict) -> set[str] | None:
    """The parties the values of `steps` count twice, `None` where they count none."""
    evaluation, _ = _evaluated(roles, flows, *steps)
    assert evaluation.counted_twice.cut is None
    return (found := evaluation.counted_twice.found) and set(found.refs)


def _built(roles: tuple[str, ...], flows: list[_Row], *steps: dict) -> tuple[dict, list[dict]]:
    """The figure of each row `steps` gives over `flows`, by the row's members and period, and the
    build's warnings."""
    evaluation, definition = _evaluated(roles, flows, *steps)
    frame = evaluation.frame
    keys = [name for name in (*_WORDS, "time_period") if name in frame.columns]
    figures = {
        tuple(row[key] for key in keys): pytest.approx(row["value"])
        for row in frame.table.to_pylist()
    }
    warnings = build.left_out_warnings(
        build.parties_left_out(evaluation.steps), definition=definition, fields={}
    )
    return figures, warnings


_NO_SIDES = Sides((), {})


def _sides(definition: dict[str, Any]) -> Sides:
    return Sides(definition["steps"], {})


_PROVIDER = ("financingProvider",)
_RECIPIENT = ("financingRecipient",)
_FLOW = ("financingProvider", "financingRecipient")


def _sum(*by: str, operation: str = "sum", source: str = "a", name: str = "t") -> dict:
    return {
        "as": name,
        "op": "aggregate",
        "input": source,
        "by": [*by, "period"],
        "operation": operation,
    }


def _top(source: str = "a") -> dict:
    return {"as": "top", "op": "rank", "input": source, "by": "value", "limit": 5}


def _nigeria() -> dict:
    where = {"column": "recipient", "in": ["country/NGA"]}
    return {"as": "nigeria", "op": "filter", "input": "a", "where": where}


def _share_by_provider(source: str, match: str) -> dict:
    return {
        "as": "part",
        "op": "share",
        "input": source,
        "of": "a",
        "by": "provider",
        "match": match,
    }


# Uganda has a row on both sides in 2020 and on one in 2019.
_UGANDA = ("some_periods_unmatched", "us", 1)


@pytest.mark.parametrize(
    ("step", "left_out"),
    [
        ({"op": "compare"}, [("unmatched", "us", 2), ("unmatched", "uk", 1), _UGANDA]),
        (
            {"op": "compare", "operation": "sum"},
            [("unmatched", "us", 2), ("unmatched", "uk", 1), _UGANDA],
        ),
        # A total no line divides by is left out of nothing.
        (
            {"op": "share", "by": "recipient", "match": "keyed"},
            [("unmatched", "us", 2), _UGANDA],
        ),
        ({"op": "share", "by": "recipient", "match": "pooled"}, [_UGANDA]),
    ],
    ids=["compare", "sum", "share", "pooled-share"],
)
def test_a_step_counts_the_members_one_side_alone_has(step, left_out):
    flows = [
        ("country/USA", "country/KEN", "2020", 1.0),
        ("country/USA", "country/TZA", "2020", 1.0),
        ("country/USA", "country/UGA", "2019", 1.0),
        ("country/USA", "country/UGA", "2020", 1.0),
        ("country/GBR", "country/UGA", "2020", 1.0),
        ("country/GBR", "country/GHA", "2020", 1.0),
    ]

    def of(name: str, provider: str) -> list[dict]:
        where = {"column": "provider", "in": [provider]}
        return [
            {"as": f"{name}_rows", "op": "filter", "input": "a", "where": where},
            {"as": name, "op": "aggregate", "input": f"{name}_rows", "by": "recipient"},
        ]

    evaluation, definition = _evaluated(
        _FLOW,
        flows,
        *of("us", "country/USA"),
        *of("uk", "country/GBR"),
        {"as": "s", "input": "us", "of": "uk", **step},
    )

    warnings = build.keys_left_out_warnings(
        build.keys_left_out(evaluation, definition=definition),
        sides=_sides(definition),
        fields={"country/KEN": {"label": "Kenya"}},
    )

    params = [warning["params"] for warning in warnings]
    assert [(found["kind"], found["input"], found["count"]) for found in params] == left_out
    assert {found["step"] for found in params} == {"s"}
    assert all(len(found["members"]) == found["count"] for found in params)
    assert (params[-1]["rows"], params[-1]["members"][0]["id"]) == (1, "country/UGA")
    if len(params) > 1:
        assert params[0]["members"][0] == {"id": "country/KEN", "label": "Kenya"}
    assert params[0].keys() <= warning_params()["members_left_out"]


@pytest.mark.parametrize(
    "step",
    [
        {"op": "share", "by": "recipient", "match": "keyed"},
        {"op": "share", "by": "recipient", "match": "keyed", "operation": "quotient"},
        {"op": "compare"},
        {"op": "compare", "operation": "sum"},
        {"op": "join", "by": "recipient"},
    ],
    ids=["share", "quotient", "compare", "sum", "join"],
)
def test_a_member_both_sides_have_in_no_common_year_is_told_from_one_with_no_match(step):
    flows: list[_Row] = [
        ("country/USA", "country/KEN", "2019", 1.0),
        ("country/GBR", "country/KEN", "2020", 1.0),
        ("country/USA", "country/TZA", "2020", 1.0),
        ("country/USA", "country/UGA", "2020", 1.0),
        ("country/GBR", "country/UGA", "2020", 1.0),
    ]
    steps = [
        {
            "as": name,
            "op": "filter",
            "input": "a",
            "where": {"column": "provider", "in": [provider]},
        }
        for name, provider in (("us_rows", "country/USA"), ("uk_rows", "country/GBR"))
    ]
    steps += [_sum("recipient", name="us", source="us_rows")]
    uk = _sum("recipient", name="uk", source="uk_rows", operation="max")
    if step["op"] == "join":
        # A join takes two variables, so its other side is a share.
        uk = {**uk, "op": "share", "of": "uk_rows", "by": "recipient", "match": "keyed"}
        del uk["operation"]
    steps += [uk]
    evaluation, definition = _evaluated(
        _FLOW, flows, *steps, {"as": "s", "input": "us", "of": "uk", **step}
    )

    warnings = build.keys_left_out_warnings(
        build.keys_left_out(evaluation, definition=definition), sides=_sides(definition), fields={}
    )

    assert [
        (found["kind"], found["input"], found["count"], [m["id"] for m in found["members"]])
        for found in (warning["params"] for warning in warnings)
    ] == [
        ("unmatched", "us", 1, ["country/TZA"]),
        ("period_unmatched", "us", 1, ["country/KEN"]),
    ]


def test_a_member_a_quotient_would_divide_by_zero_is_named():
    flows: list[_Row] = [
        ("country/USA", "country/KEN", "2020", 1.0),
        ("country/USA", "country/UGA", "2020", 1.0),
        ("country/GBR", "country/KEN", "2020", 0.0),
        ("country/GBR", "country/UGA", "2020", 2.0),
    ]
    steps = [
        {
            "as": name,
            "op": "filter",
            "input": "a",
            "where": {"column": "provider", "in": [provider]},
        }
        for name, provider in (("us", "country/USA"), ("uk", "country/GBR"))
    ]
    share = {"as": "s", "op": "share", "input": "us", "of": "uk", "by": "recipient"}
    evaluation, definition = _evaluated(
        _FLOW, flows, *steps, {**share, "match": "keyed", "operation": "quotient"}
    )

    [warning] = build.keys_left_out_warnings(
        build.keys_left_out(evaluation, definition=definition), sides=_sides(definition), fields={}
    )
    params = warning["params"]

    assert (params["kind"], params["input"], params["count"]) == ("zero_denominator", "us", 1)
    assert [member["id"] for member in params["members"]] == ["country/KEN"]


def test_a_combination_left_out_names_no_member_that_keeps_other_rows():
    flows: list[_Row] = [
        ("country/FRA", "country/KEN", "2020", 5.0),
        ("country/FRA", "country/UGA", "2020", 1.0),
        ("country/USA", "country/KEN", "2020", 1.0),
        ("country/USA", "country/GHA", "2020", 5.0),
    ]
    where = {"column": "value", "comparison": "<", "value": 5}
    part = {"as": "part", "op": "filter", "input": "a", "where": where}
    both = {"as": "s", "op": "compare", "input": "a", "of": "part"}
    evaluation, definition = _evaluated(_FLOW, flows, part, both)

    [warning] = build.keys_left_out_warnings(
        build.keys_left_out(evaluation, definition=definition), sides=_sides(definition), fields={}
    )
    params = warning["params"]

    assert [{node["id"] for node in key} for key in params["combinations"]] == [
        {"country/FRA", "country/KEN"},
        {"country/USA", "country/GHA"},
    ]
    assert [member["id"] for member in params["members"]] == ["country/GHA"]
    assert params["count"] == 2
    assert params.keys() <= warning_params()["members_left_out"]


@pytest.mark.parametrize("operation", ["share", "quotient"])
def test_a_total_a_share_leaves_out_of_its_of_input_is_no_unmatched_member(operation):
    flows: list[_Row] = [
        ("DACCountriesTotal", "country/NGA", "2020", 10.0),
        ("ArcusFoundation", "country/NGA", "2020", 2.0),
        ("country/DEU", "country/NGA", "2020", 3.0),
    ]
    where = {"column": "provider", "in": ["DACCountriesTotal", "ArcusFoundation"]}
    # Germany stands beside the total in `a` alone, so the share leaves it out of `a` alone.
    kept = {"as": "kept", "op": "filter", "input": "a", "where": where}
    share = {**_share_by_provider("kept", "keyed"), "operation": operation}
    evaluation, definition = _evaluated(_FLOW, flows, kept, share)

    assert evaluation.frame.table.num_rows == 1
    assert [entry.parties for entry in build.parties_left_out(evaluation.steps)] == [
        ("DACCountriesTotal",)
    ]
    assert build.keys_left_out(evaluation, definition=definition) == []


def _left_out(evaluation: Evaluation, definition: dict[str, Any]) -> list[dict]:
    warnings = build.keys_left_out_warnings(
        build.keys_left_out(evaluation, definition=definition), sides=_sides(definition), fields={}
    )
    for warning in warnings:
        assert not schema_errors("Warning", warning)
    return [warning["params"] for warning in warnings]


def _years(party: str, *years: int, value: float = 1.0) -> list[_Row]:
    return [(party, str(year), value) for year in years]


@pytest.mark.parametrize("change", ["difference", "relative"])
def test_a_growth_names_the_members_it_can_state_no_change_for(change):
    flows = [
        *_years("country/KEN", 2018, 2019, 2020),
        *_years("country/GHA", 2019, 2020),
        *_years("country/TZA", 2018, 2019),
        *_years("country/UGA", 2016),
        *_years("country/NGA", 2018, value=0.0),
        *_years("country/NGA", 2020),
    ]
    growth = {"as": "g", "op": "growth", "input": "a", "operation": change}

    evaluation, definition = _evaluated(
        _RECIPIENT, flows, {**growth, "period": {"from": 2018, "to": 2020}}
    )

    no_rate = [("no_rate", ["country/NGA"])] if change == "relative" else []
    assert [
        (found["kind"], [node["id"] for node in found["members"]])
        for found in _left_out(evaluation, definition)
    ] == [
        ("first_year_missing", ["country/GHA", "country/UGA"]),
        ("last_year_missing", ["country/TZA"]),
        *no_rate,
    ]


def test_a_rank_names_the_first_20_members_with_no_figure_in_its_period():
    codes = [
        "AFG",
        "AGO",
        "ALB",
        "ARG",
        "ARM",
        "AZE",
        "BDI",
        "BEN",
        "BFA",
        "BGD",
        "BIH",
        "BLR",
        "BOL",
        "BRA",
        "BTN",
        "BWA",
        "CAF",
        "CHN",
        "CIV",
        "CMR",
        "COD",
        "COG",
        "COL",
        "COM",
        "CPV",
    ]
    flows = _years("country/KEN", 2020)
    for code in codes:
        flows += _years(f"country/{code}", 2019)
    rank = {"as": "r", "op": "rank", "input": "a", "by": "value", "period": 2020}

    evaluation, definition = _evaluated(_RECIPIENT, flows, rank)

    [found] = _left_out(evaluation, definition)
    assert (found["kind"], found["count"]) == ("no_figure_in_period", 25)
    assert [node["id"] for node in found["members"]] == [f"country/{code}" for code in codes[:20]]


@pytest.mark.parametrize(
    ("step", "kinds"),
    [
        ({"op": "compare"}, [("us", 1), ("uk", 2)]),
        ({"op": "share", "by": "recipient", "match": "keyed"}, [("us", 1)]),
        ({"op": "join", "by": "recipient"}, [("us", 1), ("uk", 2)]),
    ],
    ids=["compare", "share", "join"],
)
def test_a_step_names_the_members_that_lose_the_years_one_side_has(step, kinds):
    flows: list[_Row] = [
        *(("country/USA", "country/KEN", year, 1.0) for year in ("2017", "2020")),
        *(("country/GBR", "country/KEN", year, 1.0) for year in ("2018", "2019", "2020")),
    ]
    us, uk = (
        {
            "as": name,
            "op": "filter",
            "input": "a",
            "where": {"column": "provider", "in": [provider]},
        }
        for name, provider in (("us_rows", "country/USA"), ("uk_rows", "country/GBR"))
    )
    by_recipient = _sum("recipient", name="us", source="us_rows")
    other = _sum("recipient", name="uk", source="uk_rows")
    if step["op"] == "join":
        # A join takes two variables, so its other side is a share.
        other = {"as": "uk", "op": "share", "input": "uk_rows", "of": "uk_rows"}
        other |= {"by": "recipient", "match": "keyed"}

    evaluation, definition = _evaluated(
        _FLOW, flows, us, uk, by_recipient, other, {"as": "s", "input": "us", "of": "uk", **step}
    )

    found = _left_out(evaluation, definition)
    assert {entry["kind"] for entry in found} == {"some_periods_unmatched"}
    assert [(entry["input"], entry["rows"]) for entry in found] == kinds
    assert {node["id"] for entry in found for node in entry["members"]} == {"country/KEN"}


def test_a_step_with_one_line_states_the_years_it_leaves_out_and_no_member():
    flows: list[_Row] = [
        *(("country/USA", "country/KEN", year, 1.0) for year in ("2019", "2020")),
        ("country/GBR", "country/KEN", "2020", 1.0),
    ]
    steps = []
    for name, provider in (("us", "country/USA"), ("uk", "country/GBR")):
        where = {"column": "provider", "in": [provider]}
        steps += [
            {"as": f"{name}_rows", "op": "filter", "input": "a", "where": where},
            _sum(name=name, source=f"{name}_rows"),
        ]

    evaluation, definition = _evaluated(
        _FLOW, flows, *steps, {"as": "s", "op": "compare", "input": "us", "of": "uk"}
    )

    assert _left_out(evaluation, definition) == [
        {"kind": "some_periods_unmatched", "step": "s", "input": "us", "rows": 1}
    ]


@pytest.mark.parametrize(
    ("step", "asked", "present", "short"),
    [
        ({"op": "aggregate", "by": "recipient", "period": "all"}, 4, 4, ["GHA", "NGA", "TZA"]),
        # A mean of every place's years counts Kenya's more often than the others'.
        (
            {"op": "aggregate", "by": [], "period": "all", "operation": "mean"},
            4,
            4,
            ["GHA", "NGA", "TZA"],
        ),
        ({"op": "rank", "by": "value", "period": "all"}, 4, 4, ["GHA", "NGA", "TZA"]),
        ({"op": "rank", "by": "value", "period": {"last": 2}}, 2, 2, ["GHA", "TZA"]),
        # No member has 2015 or 2016, and Kenya has every other year.
        (
            {"op": "rank", "by": "value", "period": {"from": 2015, "to": 2020}},
            6,
            4,
            ["GHA", "NGA", "TZA"],
        ),
        ({"op": "rank", "by": "value", "period": 2020}, None, None, []),
    ],
    ids=["sum", "mean", "rank-all", "rank-last", "rank-span", "one-year"],
)
def test_a_value_of_several_years_is_served_and_says_which_years_are_missing(
    step, asked, present, short
):
    # Under half of the members' years are there.
    flows = [
        *_years("country/KEN", 2017, 2018, 2019, 2020),
        *_years("country/GHA", 2020),
        *_years("country/NGA", 2018),
        *_years("country/TZA", 2019),
    ]

    evaluation, definition = _evaluated(_RECIPIENT, flows, {"as": "s", "input": "a", **step})
    warnings = build.years_warnings(
        build.years_lacking(evaluation, definition=definition, lines=_lines(_RECIPIENT)),
        sides=_sides(definition),
        fields={},
    )

    if asked is None:
        assert warnings == []
        return
    [warning] = warnings
    assert not schema_errors("Warning", warning)
    params = warning["params"]
    assert params.keys() <= warning_params()["date_coverage_partial"]
    assert (params["years"], params["years_present"], params["count"]) == (
        asked,
        present,
        len(short),
    )
    assert [node["id"] for node in params["members"]] == [f"country/{code}" for code in short]


_SPARSE_YEARS = [
    *_years("country/KEN", 2017),
    *_years("country/GHA", 2018),
    *_years("country/NGA", 2019),
]


@pytest.mark.parametrize(
    ("step", "present"),
    [
        ({"op": "aggregate", "by": "recipient", "allow_sparse": True}, 3),
        ({"op": "aggregate", "by": ["period", "recipient"], "allow_sparse": True}, 3),
        ({"op": "rank", "by": "value", "period": "all", "per_period": True}, 3),
        # A grid that is half full or more needs no caution.
        ({"op": "rank", "by": "value", "period": 2018}, None),
        ({"op": "rank", "by": "value", "period": "all"}, None),
    ],
    ids=["aggregate", "by-period-too", "each-year", "one-year", "value-of-years"],
)
def test_a_step_served_with_under_half_of_its_combinations_says_so(step, present):
    # Each place has the figures of two providers for its one year of three.
    flows = [
        (provider, *row) for row in _SPARSE_YEARS for provider in ("country/FRA", "country/DEU")
    ]
    if step["op"] == "rank":
        flows, roles = _SPARSE_YEARS, _RECIPIENT
    else:
        roles = _FLOW

    evaluation, definition = _evaluated(roles, flows, {"as": "s", "input": "a", **step})
    warnings = build.cells_warnings(
        build.cells_short(evaluation, definition=definition, lines=_lines(roles)),
        sides=_sides(definition),
    )

    if present is None:
        assert warnings == []
        return
    [warning] = warnings
    assert not schema_errors("Warning", warning)
    assert warning["params"] == {"step": "s", "input": "a", "present": present, "expected": 9}
    assert warning["params"].keys() <= warning_params()["combinations_missing"]
    assert warning["detail"] == "Only 3 of 9 combinations of recipient and year have a figure."


@pytest.mark.parametrize("met", [True, False], ids=["donors-share-recipients", "donors-apart"])
def test_a_sum_of_few_of_its_combinations_is_refused_unless_it_allows_them(met):
    """Also where no two donors give to one recipient, so that each sum has one row."""
    donors = ("country/FRA", "country/DEU")
    flows = [
        (donor, *row)
        for at, row in enumerate(_SPARSE_YEARS)
        for donor in (donors if met else donors[at % 2 :][:1])
    ]
    step = {"as": "s", "op": "aggregate", "input": "a", "by": "recipient"}

    with pytest.raises(AnalysisRefused) as refused:
        _evaluated(_FLOW, flows, step)

    assert refused.value.code is RefusalCode.COVERAGE_INSUFFICIENT
    detail = step_refusal_detail(refused.value, {"steps": [step]}, lines=_lines(_FLOW))
    assert "only 3 of the 9 combinations" in detail
    assert "allow_sparse to true" in detail


def test_a_rank_counts_the_pairs_that_have_a_figure_and_the_years_that_anyone_has():
    # Three pairs of the nine that the donors and recipients make, and no figure in 2018.
    flows = [
        ("country/FRA", *_years("country/KEN", 2017)[0]),
        ("country/DEU", *_years("country/GHA", 2019)[0]),
        ("country/USA", *_years("country/NGA", 2020)[0]),
    ]
    rank = {"as": "s", "op": "rank", "input": "a", "by": "value", "period": "all"}

    evaluation, definition = _evaluated(_FLOW, flows, {**rank, "per_period": True})
    short = build.cells_short(evaluation, definition=definition, lines=_lines(_FLOW))

    [warning] = build.cells_warnings(short, sides=_sides(definition))
    assert warning["params"] == {"step": "s", "input": "a", "present": 3, "expected": 9}
    assert "of donor, recipient, and year" in str(warning["detail"])


@pytest.mark.parametrize("op", ["aggregate", "rank"])
@pytest.mark.parametrize(
    ("years", "full"), [((2018, 2019, 2020), True), ((), False)], ids=["years", "few-years"]
)
def test_a_code_that_a_member_has_nothing_under_is_no_gap(years, full, op):
    """Each recipient has one purpose of three, and the second case one year of three."""
    roles = (*_FLOW, "stat_var_crsPurpose")
    flows = [
        (donor, recipient, f"purpose/{at}", str(year), 1.0)
        for at, recipient in enumerate(("country/KEN", "country/GHA", "country/NGA"))
        for year in (years or (2018 + at,))
        for donor in ("country/FRA", "country/DEU")
    ]
    keys = frozenset({"provider", "recipient", "crsPurpose"})
    lines = {"a": Lines(keys=keys, slots=frozenset({"crsPurpose"}))}
    step: dict[str, Any] = {"as": "s", "op": "aggregate", "input": "a"}
    step |= {"by": ["recipient", "crsPurpose"]}
    if op == "rank":
        step = {"as": "s", "op": "rank", "input": "a", "by": "value", "period": "all"}
        step["per_period"] = True

    def cells(**stated: Any) -> list[tuple[int, int, tuple[str, ...]]]:
        evaluation, definition = _evaluated(roles, flows, step | stated, lines=lines)
        short = build.cells_short(evaluation, definition=definition, lines=lines)
        return [(found.present, found.expected, found.columns) for found in short]

    if full:
        assert cells() == []
    elif op == "rank":
        assert cells() == [(6, 18, ("provider", "recipient"))]
    else:
        with pytest.raises(AnalysisRefused) as refused:
            cells()
        assert refused.value.code is RefusalCode.COVERAGE_INSUFFICIENT
        assert "breakdown_columns" not in refused.value.refusal.fix
        assert cells(allow_sparse=True) == [(3, 9, ("recipient",))]


def test_an_aggregate_with_one_row_a_line_by_its_columns_has_no_floor_and_no_caution():
    step = {"as": "s", "op": "aggregate", "input": "a", "by": "recipient"}

    evaluation, definition = _evaluated(_RECIPIENT, _SPARSE_YEARS, step)

    assert evaluation.frame.num_rows == 3
    assert build.cells_short(evaluation, definition=definition, lines=_lines(_RECIPIENT)) == []


def test_data_of_every_second_year_names_only_the_member_that_missed_a_round():
    flows = [
        *_years("country/KEN", 2016, 2018, 2020),
        *_years("country/GHA", 2016, 2018, 2020),
        *_years("country/NGA", 2016, 2020),
    ]
    rank = {"as": "r", "op": "rank", "input": "a", "by": "value", "period": "all"}

    evaluation, definition = _evaluated(_RECIPIENT, flows, rank)

    [found] = build.years_lacking(evaluation, definition=definition, lines=_lines(_RECIPIENT))
    assert (found.asked, found.present, found.keys) == (5, 3, (("country/NGA",),))


def test_a_value_of_years_every_member_has_carries_no_caution():
    flows = [*_years("country/KEN", 2019, 2020), *_years("country/GHA", 2019, 2020)]
    rank = {"as": "r", "op": "rank", "input": "a", "by": "value", "period": "all"}

    evaluation, definition = _evaluated(_RECIPIENT, flows, rank)

    assert build.years_lacking(evaluation, definition=definition, lines=_lines(_RECIPIENT)) == []


@pytest.mark.parametrize("shared", [False, True], ids=["peaks", "shares-of-peaks"])
def test_a_mean_of_each_members_peak_lacks_no_years(shared):
    flows = [
        *_years("country/KEN", 2015, value=3.0),
        *_years("country/KEN", 2019),
        *_years("country/GHA", 2015),
        *_years("country/GHA", 2019, value=3.0),
    ]
    peak = {"op": "aggregate", "input": "a", "by": "recipient", "period": "all"}
    steps = [{"as": "peaks", "operation": "max", **peak}]
    if shared:
        of_peaks = {"input": "peaks", "of": "peaks", "by": "recipient", "match": "keyed"}
        steps.append({"as": "parts", "op": "share", **of_peaks})
    mean = {"op": "aggregate", "by": [], "period": "all", "operation": "mean"}
    steps.append({"as": "m", "input": steps[-1]["as"], **mean})

    evaluation, definition = _evaluated(_RECIPIENT, flows, *steps)

    lacking = build.years_lacking(evaluation, definition=definition, lines=_lines(_RECIPIENT))
    # The peaks come from 2015 and 2019, and no member has a figure between them.
    assert [entry.step for entry in lacking] == ["peaks"]


@pytest.mark.parametrize(
    "divided",
    [
        {"op": "share", "by": "recipient", "match": "keyed"},
        {"op": "compare", "by": "recipient"},
    ],
    ids=["share", "compare"],
)
def test_a_mean_of_amounts_over_each_members_peak_lacks_no_years(divided):
    flows = [
        *_years("country/KEN", 2015, value=3.0),
        *_years("country/KEN", 2017, 2019),
        *_years("country/GHA", 2015, 2017),
        *_years("country/GHA", 2019, value=3.0),
    ]
    by_recipient = {"op": "aggregate", "input": "a", "by": "recipient"}
    steps = [
        {"as": "yearly", "operation": "sum", **by_recipient},
        {"as": "peaks", "operation": "max", "period": "all", **by_recipient},
        {"as": "parts", "input": "yearly", "of": "peaks", **divided},
        {
            "as": "m",
            "op": "aggregate",
            "input": "parts",
            "by": "recipient",
            "period": "all",
            "operation": "mean",
        },
    ]

    evaluation, definition = _evaluated(_RECIPIENT, flows, *steps)

    lacking = build.years_lacking(evaluation, definition=definition, lines=_lines(_RECIPIENT))
    assert "m" not in {entry.step for entry in lacking}


def test_a_step_says_how_many_rows_state_no_unit(monkeypatch):
    flows = [*_years("country/KEN", 2019, 2020), *_years("country/GHA", 2019, 2020)]
    stored = _Flows.stored_frame

    def without_a_unit(self, version):
        table = stored(self, version).table
        rows = [
            row | {"unit": None if at == 3 else "USD"} for at, row in enumerate(table.to_pylist())
        ]
        return frame_of_rows(tuple(table.column_names), [tuple(row.values()) for row in rows])

    monkeypatch.setattr(_Flows, "stored_frame", without_a_unit)

    evaluation, definition = _evaluated(_RECIPIENT, flows, _sum("recipient"))

    [found] = _left_out(evaluation, definition)
    assert (found["kind"], found["rows"], found["step"], found["input"]) == (
        "unit_missing",
        1,
        "t",
        "a",
    )


def _in_2020(**amounts: float) -> list[_Row]:
    return [(party.replace("_", "/"), "2020", value) for party, value in amounts.items()]


@pytest.mark.parametrize(
    ("roles", "flows", "steps", "figures", "left_out"),
    [
        (_PROVIDER, _in_2020(country_DEU=-5.0, country_FRA=2.0), [_sum()], {("2020",): -3}, []),
        (_PROVIDER, _in_2020(DACOfficialDonors=30.0), [_sum()], {("2020",): 30}, []),
        (
            _PROVIDER,
            _in_2020(DACOfficialDonors=30.0, DACPrivateDonors=4.0),
            [_sum()],
            {("2020",): 34},
            [],
        ),
        (
            _PROVIDER,
            _in_2020(DACOfficialDonors=30.0, ArcusFoundation=1.0),
            [_sum()],
            {("2020",): 31},
            [],
        ),
        (
            _PROVIDER,
            [
                ("DACCountriesTotal", "2018", 10.0),
                ("country/DEU", "2019", 3.0),
                ("country/FRA", "2019", 2.0),
            ],
            [_sum()],
            {("2018",): 10, ("2019",): 5},
            [],
        ),
        (
            _FLOW,
            [
                ("country/DEU", "DACAfrica", "2020", 10.0),
                ("country/FRA", "country/KEN", "2020", 3.0),
                ("country/FRA", "country/NGA", "2020", 2.0),
            ],
            [_sum("provider")],
            {("country/DEU", "2020"): 10, ("country/FRA", "2020"): 5},
            [],
        ),
        (
            _PROVIDER,
            _in_2020(DACCountriesTotal=5.0, country_DEU=3.0, country_FRA=2.0),
            [_sum()],
            {("2020",): 5},
            [("total", 1, ["DACCountriesTotal"])],
        ),
        (
            _PROVIDER,
            _in_2020(
                DACOfficialDonors=5.0, DACCountriesTotal=4.0, country_DEU=3.0, country_FRA=2.0
            ),
            [_sum()],
            {("2020",): 5},
            [("total", 2, ["DACCountriesTotal", "DACOfficialDonors"])],
        ),
        # A state outside the United Nations, a territory and a former state, each beside the
        # total of its region.
        (
            _RECIPIENT,
            _in_2020(
                DACAsia=3.0,
                country_PSE=3.0,
                DACPolynesia=2.0,
                country_TKL=2.0,
                DACCaribbean=1.0,
                country_ANT=1.0,
            ),
            [_sum()],
            {("2020",): 6},
            [("total", 3, ["DACAsia", "DACCaribbean", "DACPolynesia"])],
        ),
        (
            _RECIPIENT,
            _in_2020(country_KEN=3.0, country_NGA=2.0, DACAllRecipients=5.0),
            [
                {
                    "as": "part",
                    "op": "share",
                    "input": "a",
                    "of": "a",
                    "by": "recipient",
                    "match": "pooled",
                }
            ],
            {("country/KEN", "2020"): 60, ("country/NGA", "2020"): 40},
            [("total", 1, ["DACAllRecipients"])],
        ),
        (
            _PROVIDER,
            _in_2020(DACOfficialDonors=30.0, country_DEU=3.0, country_FRA=4.0),
            [_top()],
            {("country/FRA", "2020"): 4, ("country/DEU", "2020"): 3},
            [("total", 1, ["DACOfficialDonors"])],
        ),
        (
            _FLOW,
            [
                ("DACOfficialDonors", "country/KEN", "2020", 30.0),
                ("ArcusFoundation", "country/KEN", "2020", 1.0),
                ("ArcusFoundation", "country/NGA", "2020", 2.0),
            ],
            [_sum("recipient"), _top("t")],
            {("country/KEN", "2020"): 31, ("country/NGA", "2020"): 2},
            [],
        ),
        # DAC countries gave 10 of its 13 to Nigeria.
        (
            _FLOW,
            [
                ("DACCountriesTotal", "country/NGA", "2020", 10.0),
                ("DACCountriesTotal", "country/KEN", "2020", 3.0),
                ("country/DEU", "country/KEN", "2020", 1.0),
            ],
            [_nigeria(), _share_by_provider("nigeria", "keyed")],
            {("DACCountriesTotal", "2020"): 1000 / 13},
            [],
        ),
        # Everything is 13: the 10 to Nigeria, and the 3 to Kenya that Germany's 3 stand for.
        (
            _FLOW,
            [
                ("DACCountriesTotal", "country/NGA", "2020", 10.0),
                ("DACCountriesTotal", "country/KEN", "2020", 3.0),
                ("country/DEU", "country/KEN", "2020", 3.0),
            ],
            [_share_by_provider("a", "pooled")],
            {("DACCountriesTotal", "2020"): 100, ("country/DEU", "2020"): 300 / 13},
            [("total", 1, ["DACCountriesTotal"])],
        ),
        (
            _PROVIDER,
            _in_2020(DACCountriesTotal=5.0, country_DEU=3.0, country_FRA=2.0),
            [_sum(operation="mean")],
            {("2020",): 2.5},
            [("total", 1, ["DACCountriesTotal"])],
        ),
        (
            _PROVIDER,
            [
                ("DACCountriesTotal", "2020", 5.0),
                ("country/DEU", "2020", 3.0, "Modelled"),
                ("country/FRA", "2020", 2.0, "Modelled"),
            ],
            [_sum()],
            {("2020",): 5},
            [("total", 1, ["DACCountriesTotal"])],
        ),
        # The DAC total counts Romania, and the total of the other providers does not.
        (
            _PROVIDER,
            _in_2020(DACCountriesTotal=7.0, country_DEU=3.0, country_ROU=4.0),
            [_sum()],
            {("2020",): 7},
            [("total", 1, ["DACCountriesTotal"])],
        ),
        (
            _PROVIDER,
            _in_2020(DACNonDACCountries=10.0, country_ROU=4.0),
            [_sum()],
            {("2020",): 14},
            [],
        ),
        (
            _RECIPIENT,
            [
                ("DACAfrica", "1980", 10.0),
                ("DACSouthOfSahara", "1980", 10.0),
                ("DACEasternAfrica", "1980", 10.0),
                ("EastAfricanCommunity", "1980", 4.0),
                ("country/KEN", "1980", 6.0),
                ("DACAsia", "1980", 5.0),
                ("DACSouthAndCentralAsia", "1980", 5.0),
                ("IndusBasinDevelopmentFund", "1980", 2.0),
                ("country/PAK", "1980", 3.0),
            ],
            [_sum()],
            {("1980",): 15},
            [
                (
                    "total",
                    5,
                    [
                        "DACAfrica",
                        "DACAsia",
                        "DACEasternAfrica",
                        "DACSouthAndCentralAsia",
                        "DACSouthOfSahara",
                    ],
                )
            ],
        ),
        (
            _PROVIDER,
            _in_2020(DACOfficialDonors=30.0, country_DEU=3.0),
            [_top(), _sum(source="top")],
            {("2020",): 3},
            [("total", 1, ["DACOfficialDonors"])],
        ),
    ],
    ids=[
        "members",
        "a-total-alone",
        "two-whole-totals-of-two-classes",
        "a-whole-total-beside-a-party-of-another-class",
        "a-year-that-holds-only-a-total",
        "a-provider-whose-only-record-is-a-regional-total",
        "a-total-its-members-add-up-to",
        "every-total-inside-a-whole-one-the-members-add-up-to",
        "a-territory-and-states-outside-the-united-nations",
        "a-share-of-the-members-total",
        "a-rank-keeps-the-members-rows",
        "a-rank-of-a-sum-that-keeps-the-total",
        "a-keyed-share-of-a-total-that-is-the-only-record-in-one-cell",
        "a-pooled-share-of-a-total-that-is-the-only-record-in-one-cell",
        "a-mean-of-members-that-add-up-to-their-total",
        "a-total-that-states-no-method",
        "romania-inside-the-dac-total",
        "romania-beside-the-total-of-the-other-providers",
        "two-regional-bodies-inside-their-totals",
        "a-sum-of-a-rank",
    ],
)
def test_a_step_leaves_out_a_total_only_where_its_members_stand_for_it(
    roles, flows, steps, figures, left_out
):
    built, warnings = _built(roles, flows, *steps)

    assert built == figures
    assert [
        (found["kind"], found["rows"], [member["id"] for member in found["members"]])
        for found in (warning["params"] for warning in warnings)
    ] == left_out
    assert {warning["code"] for warning in warnings} <= {"members_left_out"}


@pytest.mark.parametrize(
    ("roles", "flows", "steps", "values", "named"),
    [
        (
            _PROVIDER,
            _in_2020(DACOfficialDonors=30.0, country_DEU=3.0),
            [_sum()],
            [33],
            {"DACOfficialDonors", "country/DEU"},
        ),
        # The index declares no members of the EU total.
        (
            _PROVIDER,
            _in_2020(DACEUMembers=30.0, country_DEU=3.0),
            [_sum()],
            [33],
            {"DACEUMembers", "country/DEU"},
        ),
        (
            _PROVIDER,
            _in_2020(DACCountriesTotal=100.0, country_DEU=3.0, country_FRA=1.0),
            [_sum(operation="mean")],
            [104 / 3],
            {"DACCountriesTotal", "country/DEU"},
        ),
        # Neither of the others is in the DAC total, and a max or a min takes one row alone.
        *(
            (
                _FLOW,
                [
                    ("DACCountriesTotal", "country/NGA", "2020", 100.0),
                    ("InternationalDevelopmentAssociation", "country/NGA", "2020", 20.0),
                    ("ArcusFoundation", "country/NGA", "2020", 3.0),
                ],
                [_sum("recipient", operation=operation)],
                [value],
                None,
            )
            for operation, value in (("mean", 41), ("max", 100), ("min", 3))
        ),
        # The total is of aid to Nigeria, and Germany's figure of aid to Kenya.
        (
            _FLOW,
            [
                ("DACCountriesTotal", "country/NGA", "2020", 10.0),
                ("country/DEU", "country/KEN", "2020", 3.0),
            ],
            [_sum(operation="mean")],
            [6.5],
            None,
        ),
        (
            _PROVIDER,
            _in_2020(DACCountriesTotal=10.0, country_ROU=4.0),
            [_sum()],
            [14],
            {"DACCountriesTotal", "country/ROU"},
        ),
        (
            _FLOW,
            [
                ("DACCountriesTotal", "country/KEN", "2020", 10.0),
                ("country/DEU", "DACAfrica", "2020", 4.0),
            ],
            [_sum()],
            [14],
            {"DACCountriesTotal", "country/DEU"},
        ),
        *(
            (
                ("financingExtender", *_FLOW),
                [
                    ("country/FRA", "DACCountriesTotal", "country/KEN", "2020", 10.0),
                    (extender, "country/DEU", "DACAfrica", "2020", 4.0),
                ],
                [_sum()],
                [14],
                {"DACCountriesTotal", party},
            )
            for extender, party in (
                ("country/FRA", "country/DEU"),
                ("DACCountriesTotal", "country/FRA"),
            )
        ),
        (
            _FLOW,
            [
                ("DACOfficialDonors", "country/KEN", "2020", 30.0),
                ("country/DEU", "country/KEN", "2020", 3.0),
                ("country/DEU", "country/NGA", "2020", 4.0),
            ],
            [_sum("recipient"), _top("t")],
            [4, 33],
            {"DACOfficialDonors", "country/DEU"},
        ),
    ],
    ids=[
        "a-member-that-falls-short",
        "a-total-of-no-declared-members",
        "a-mean-of-members-that-fall-short",
        "a-mean-of-a-total-and-other-donors",
        "a-max-of-a-total-and-other-donors",
        "a-min-of-a-total-and-other-donors",
        "a-mean-over-cells-of-which-one-has-only-the-total",
        "romania-beside-the-dac-total",
        "totals-that-cross-on-two-roles",
        "totals-that-cross-on-two-of-three-roles",
        "totals-that-cross-on-three-roles",
        "a-sum-under-a-rank",
    ],
)
def test_a_step_adds_a_total_beside_other_parties_and_names_one_it_includes(
    roles, flows, steps, values, named
):
    evaluation, _ = _evaluated(roles, flows, *steps)
    found = evaluation.counted_twice.found

    assert sorted(evaluation.frame.table.column("value").to_pylist()) == pytest.approx(values)
    assert (found and set(found.refs)) == named


def test_a_step_refuses_a_party_of_no_known_kind():
    steps = [_sum()]
    with pytest.raises(AnalysisRefused) as refused:
        _built(_PROVIDER, _in_2020(country_ZZZ=30.0, country_DEU=3.0), *steps)

    assert refused.value.code is RefusalCode.PLACE_LEVELS_MIXED
    detail = step_refusal_detail(refused.value, {"steps": steps}, lines=_lines(_PROVIDER))
    assert "country/ZZZ" in detail and "filter step on provider" in detail


def test_parties_apart_on_one_of_three_roles_are_added():
    roles = ("financingExtender", *_FLOW)
    flows: list[_Row] = [
        ("country/FRA", "DACCountriesTotal", "country/KEN", "2020", 10.0),
        ("country/USA", "country/DEU", "DACAfrica", "2020", 4.0),
    ]

    assert _built(roles, flows, _sum())[0] == {("2020",): 14}


@pytest.mark.parametrize(("operation", "whole"), [("share", 100), ("quotient", 1)])
def test_a_total_left_out_of_an_of_input_is_named_with_the_filter_that_keeps_it(operation, whole):
    flows: list[_Row] = [
        ("DACCountriesTotal", "country/NGA", "2020", 10.0),
        ("DACCountriesTotal", "country/KEN", "2020", 3.0),
        ("country/DEU", "country/NGA", "2020", 2.0),
        ("country/DEU", "country/KEN", "2020", 1.0),
    ]
    dac = {"column": "provider", "in": ["DACCountriesTotal"]}
    kept = {"as": "dac", "op": "filter", "input": "a", "where": dac}
    nigeria = {**_nigeria(), "input": "dac"}
    share = {**_share_by_provider("nigeria", "keyed"), "operation": operation}

    with pytest.raises(AnalysisRefused) as refused:
        _built(_FLOW, flows, kept, nigeria, share)

    names = {"DACCountriesTotal": "DAC countries, total"}
    detail = step_refusal_detail(
        refused.value,
        {"steps": [kept, nigeria, share]},
        lines=_lines(_FLOW),
        labels=lambda _refs: names,
    )
    assert "DAC countries, total (DACCountriesTotal)" in detail
    assert "left out of its of input" in detail
    # The filter the refusal advises gives the share.
    built, _ = _built(_FLOW, flows, kept, nigeria, {**share, "of": "dac"})
    assert built == {("DACCountriesTotal", "2020"): pytest.approx(whole * 10 / 13)}


@pytest.mark.parametrize(
    ("total", "body"),
    [
        ("DACEasternAfrica", "EastAfricanCommunity"),
        ("DACSouthAndCentralAsia", "IndusBasinDevelopmentFund"),
    ],
)
def test_a_regional_body_beside_the_total_that_counts_it_is_named(total, body):
    flows = [(total, "1990", 10.0), (body, "1990", 4.0)]

    evaluation, _ = _evaluated(_RECIPIENT, flows, _sum())
    found = evaluation.counted_twice.found

    assert evaluation.frame.table.column("value").to_pylist() == [14]
    assert found is not None and set(found.refs) == {total, body}


def test_every_country_a_dac_table_publishes_is_in_a_total_that_can_count_it():
    index = current_release().views.code_index
    tables = {f"provenance/OECDDAC{table}" for table in ("1", "2A", "2B")}
    providers = {"DACCountriesTotal", "DACNonDACCountries"}
    regions = {ref for ref, row in index.parties.items() if row.totals is not None} - providers
    for axis, totals in (("origin", providers), ("destination", regions)):
        countries = {
            ref
            for ref, row in index.parties.items()
            if ref.startswith("country/")
            and any((table, axis) in row.published for table in tables)
        }
        assert countries
        counted = frozenset().union(*(total_members(index, total) or () for total in totals))
        assert countries <= counted


def test_two_sums_that_share_a_party_name_it():
    flows: list[_Row] = [("DACCountriesTotal", "2020", 10.0), ("country/DEU", "2020", 3.0)]
    flows.append(("country/GBR", "2020", 2.0))

    def kept(name: str, *parties: str) -> list[dict]:
        where = {"column": "provider", "in": list(parties)}
        return [
            {"as": f"{name}_rows", "op": "filter", "input": "a", "where": where},
            {
                "as": name,
                "op": "aggregate",
                "input": f"{name}_rows",
                "by": ["period"],
                "operation": "sum",
            },
        ]

    both = {"as": "t", "op": "compare", "operation": "sum", "input": "one", "of": "other"}
    german, british = kept("one", "country/DEU"), kept("other", "country/GBR")
    apart, _ = _evaluated(_PROVIDER, flows, *german, *british, both)
    assert (apart.frame.table.column("value").to_pylist(), apart.counted_twice) == (
        [5.0],
        Checked(),
    )
    total = kept("other", "DACCountriesTotal")
    shared, _ = _evaluated(_PROVIDER, flows, *german, *total, both)
    assert shared.frame.table.column("value").to_pylist() == [13.0]
    found = shared.counted_twice.found
    assert found is not None
    assert set(found.refs) == {"DACCountriesTotal", "country/DEU"}
    assert found.member == "country/DEU"


def test_a_total_beside_the_sum_of_members_that_equals_it_is_named():
    flows = _in_2020(DACCountriesTotal=5.0, country_DEU=3.0, country_FRA=2.0)
    steps = [
        _sum(name="all"),
        {
            "as": "kept",
            "op": "filter",
            "input": "a",
            "where": {"column": "provider", "in": ["DACCountriesTotal"]},
        },
        _sum(source="kept", name="total"),
        {"as": "t", "op": "compare", "operation": "sum", "input": "all", "of": "total"},
    ]

    named = _counted_twice(_PROVIDER, flows, *steps)

    assert named is not None and "DACCountriesTotal" in named


def test_a_step_over_a_filter_that_keeps_nothing_is_told_so():
    steps = [
        {
            "as": "f",
            "op": "filter",
            "input": "a",
            "where": {"column": "value", "comparison": ">", "value": 99},
        },
        _sum(source="f"),
    ]

    with pytest.raises(AnalysisRefused) as refused:
        _built(_PROVIDER, _in_2020(country_DEU=3.0), *steps)

    assert "reads no rows" in step_refusal_detail(
        refused.value, {"steps": steps}, lines=_lines(_PROVIDER)
    )


_TOTALS = {"financingProvider": "DACCountriesTotal", "financingRecipient": "DACAfrica"}


def _donors_source(
    monkeypatch: pytest.MonkeyPatch,
    stated: dict[str, Any],
    *,
    role: str = "financingProvider",
    totals_alone_in: tuple[str, ...] = (),
    **fields: Any,
) -> StoredVersions:
    """The versions of a derived build whose input, of the base definition `stated`, stores the 10
    and 15 of two countries and a group total of 30 in the column `role`, and that total alone in
    each year of `totals_alone_in`."""
    parties = [(_TOTALS[role], 30.0), ("country/DEU", 10.0), ("country/KEN", 15.0)]
    frame = frame_of_rows(
        ("stat_var", role, "time_period", "value", "measurementMethod", "provenance", "unit"),
        [
            ("dcid:SV", party, "2020", value, None, "provenance/OECDDAC2A", "USD")
            for party, value in parties
        ]
        + [
            ("dcid:SV", _TOTALS[role], year, 30.0, None, "provenance/OECDDAC2A", "USD")
            for year in totals_alone_in
        ],
    )
    monkeypatch.setattr(build, "read_version_frame", lambda version, *, reads: frame)
    source = StoredVersions(
        stored_inputs=no_store(definitions={_A.dataset_id: stated}),
        reads={},
        enrichment=cast(Any, None),
        groupby_index=current_release().views.code_index,
        **fields,
    )
    source.stored_inputs.versions[_A.version_id] = cast(
        Any,
        SimpleNamespace(
            dataset_id=_A.dataset_id,
            version_id=_A.version_id,
            inputs={},
            facts=facts_of(dimensions=[{"name": role, "count": len(parties)}]),
        ),
    )
    return source


_TO_KENYA = {"roles": {"recipient": ["country/KEN"]}}


@pytest.mark.parametrize(
    ("stated", "role", "fields", "total"),
    [
        pytest.param(_TO_KENYA, "financingProvider", {}, 25.0, id="provider-unstated"),
        pytest.param(
            {"roles": {"provider": ["country/DEU"]}},
            "financingRecipient",
            {},
            25.0,
            id="recipient-unstated",
        ),
        pytest.param(
            {"entities": {"financingRecipient": ["country/KEN"]}},
            "financingProvider",
            {},
            25.0,
            id="version-1-definition",
        ),
        pytest.param(
            {"roles": {"provider": ["DACCountriesTotal", "country/DEU", "country/FRA"]}},
            "financingProvider",
            {},
            55.0,
            id="bound",
        ),
        pytest.param(
            {**_TO_KENYA, "open_roles": ["provider"], "party_totals": "kept"},
            "financingProvider",
            {},
            55.0,
            id="kept",
        ),
        pytest.param(
            {"open_roles": ["recipient"], "party_totals": "kept"},
            "financingProvider",
            {},
            25.0,
            id="kept-of-the-other-party",
        ),
        pytest.param(
            _TO_KENYA,
            "financingProvider",
            {"keeps_unstated_totals": True},
            55.0,
            id="rebuild-of-a-version-computed-over-every-row",
        ),
    ],
)
def test_an_input_is_read_without_the_group_totals_of_a_party_it_leaves_unstated(
    monkeypatch, stated, role, fields, total
):
    source = _donors_source(monkeypatch, stated, role=role, **fields)
    version = source.version(_A.version_id)

    frame = source.stored_frame(version)

    assert sum(frame.table.column("value").to_pylist()) == total
    left_out = total < 55
    assert source.cuts == (
        {_A.version_id: build.TotalsCut(rows=1, parties=(_TOTALS[role],))} if left_out else {}
    )
    plain = build.pricing.root_read_bytes(None, rows=3)
    assert (source.read_bytes(version, groupby=None, rows=3) > plain) == left_out


def test_a_cut_names_the_years_it_leaves_with_no_row(monkeypatch):
    source = _donors_source(monkeypatch, _TO_KENYA, totals_alone_in=("1968", "1969"))

    source.stored_frame(source.version(_A.version_id))

    assert source.cuts[_A.version_id] == build.TotalsCut(
        rows=3, parties=("DACCountriesTotal",), periods=("1968", "1969")
    )


@pytest.mark.parametrize("without", [False, True])
def test_a_version_1_recipe_reads_the_group_totals_unless_its_root_left_them_out(
    monkeypatch, without
):
    source = _donors_source(monkeypatch, _TO_KENYA)
    root = cast(Any, SimpleNamespace(source=_A.version_id, rendering={}))

    frame = source.asked_for(root, (), without_party_totals=without)

    assert sum(frame.table.column("value").to_pylist()) == (25.0 if without else 55.0)


@pytest.mark.parametrize("periods", [(), ("1968", "1969")])
def test_the_warning_of_a_cut_names_its_totals_and_its_lost_years(periods):
    [warning] = build.cut_warnings(
        {"a": build.TotalsCut(rows=2, parties=("DACCountriesTotal",), periods=periods)},
        sides=_NO_SIDES,
        fields={"DACCountriesTotal": {"label": "DAC countries"}},
    )

    assert warning["code"] == "members_left_out"
    assert warning["params"] == {
        "members": [{"id": "DACCountriesTotal", "label": "DAC countries"}],
        "kind": "total",
        "rows": 2,
        "input": "a",
        **({"periods_without_rows": list(periods)} if periods else {}),
    }
    assert ("1968 and 1969" in str(warning["detail"])) == bool(periods)


def _checked(*, tries: int = 0, codes: tuple[str, ...] = (), **build: object):
    warnings = {"warnings": [{"code": code} for code in codes]} if codes else {}
    check = AmountsCheck(rules=SHARED_AMOUNTS_RULES, tries=tries).stated
    return facts_of(build=BuildFacts(check=check, **build), **warnings)


@pytest.mark.parametrize(
    ("stored", "given", "replaced"),
    [
        (_checked(), _checked(), False),
        (_checked(), _checked(codes=("amounts_overlap",)), True),
        (_checked(codes=("places_or_donors_overlap",)), _checked(), True),
        (_checked(), _checked(codes=("reporters_summed",)), False),
        (_checked(), _checked(tries=1, codes=("amounts_overlap",)), False),
        (_checked(tries=1), _checked(tries=2), True),
        (_checked(tries=3), _checked(tries=3), False),
        (facts_of(), _checked(), True),
        (facts_of(), _checked(tries=1), True),
        (
            _checked(sums_cover_years=True),
            _checked(years_reported={}, sums_cover_years=True),
            True,
        ),
        (*[_checked(years_reported={}, sums_cover_years=True)] * 2, False),
        (
            _checked(years_reported={}),
            _checked(years_reported={}, sums_cover_years=True),
            True,
        ),
    ],
    ids=[
        "same",
        "series",
        "places",
        "another-caution",
        "settled-then-cut",
        "tried-again",
        "tried-enough",
        "no-rules",
        "no-rules-then-cut",
        "no-years",
        "same-years",
        "no-years-of-sums",
    ],
)
def test_a_version_given_again_is_replaced_where_its_check_says_more(
    monkeypatch, stored, given, replaced
):
    files = {"parquet": object()}
    row = SimpleNamespace(facts=stored, files=files)
    monkeypatch.setattr(build.v2_versions, "get_version", lambda _tx, _version_id: row)
    store = cast(Any, SimpleNamespace(transaction=nullcontext))
    again = cast(Any, SimpleNamespace(version_id="cv_a", facts=given))

    steps = [{"op": "aggregate", "period": "all", "operation": each} for each in ("mean", "sum")]
    found = build._recautioned_files(store, again, steps=steps)

    assert found == (files if replaced else None)


class _Types:
    """An `EnrichmentLookup` whose first read leaves out the type of every place but Kenya, and
    whose read of the types alone has those of `alone`."""

    def __init__(self, alone: Mapping[str, str]) -> None:
        self.alone = alone
        self.asked: list[list[str]] = []

    def lookup(self, refs: Any, *, deadline: float | None = None) -> dict[str, dict[str, str]]:
        return {ref: {"type": "Country"} if ref == "country/KEN" else {} for ref in refs}

    def types(self, refs: Any, *, deadline: float | None = None) -> dict[str, str]:
        self.asked.append(sorted(refs))
        return {ref: self.alone[ref] for ref in refs if ref in self.alone}


_COUNTRIES_ALONE = {"column": "recipient", "place_level": "Country"}


@pytest.mark.parametrize(
    "before",
    [
        [],
        [_sum("recipient", name="b")],
        [{"as": "b", "op": "compare", "input": "a", "of": "a", "operation": "sum"}],
        [{"as": "b", "op": "share", "input": "a", "of": "a", "by": "recipient", "match": "keyed"}],
    ],
    ids=["input", "sum", "compare", "share"],
)
def test_a_place_with_no_type_is_asked_for_again_and_named_where_it_has_none(before):
    flows = _in_2020(country_KEN=10.0, country_UGA=20.0, country_SSD=30.0, DACAfrica=60.0)
    types = _Types({"country/UGA": "Country"})
    steps = [
        *before,
        {"as": "k", "op": "filter", "input": "b" if before else "a", "where": _COUNTRIES_ALONE},
    ]
    definition = canonical_definition(
        {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": steps}
    )
    source = flow_source(_RECIPIENT, flows)
    source.enrichment = cast(Any, types)
    source = source.reading(definition, lines=_lines(_RECIPIENT))

    evaluation = compute_analysis(
        derived_request(definition, versions={"a": _A}, lines=_lines(_RECIPIENT)),
        source=source,
        memberships=source.memberships,
    ).evaluation

    kept = evaluation.frame.table.column("financingRecipient").to_pylist()
    assert sorted(kept) == ["country/KEN", "country/UGA"]
    # The check of missing codes reads the same types, and asks no third time.
    assert source._at_level(["country/SSD", "country/UGA"], "Country") == {"country/UGA"}
    assert types.asked == [["DACAfrica", "country/SSD", "country/UGA"]]
    [warning] = build.keys_left_out_warnings(
        build.keys_left_out(
            evaluation, definition=definition, parties=current_release().views.code_index.parties
        ),
        sides=_sides(definition),
        fields={"country/SSD": {"label": "South Sudan"}},
    )
    assert not schema_errors("Warning", warning)
    # The index has Africa's total as a group.
    assert warning["params"] == {
        "members": [{"id": "country/SSD", "label": "South Sudan"}],
        "count": 1,
        "kind": "level_unknown",
        "step": "k",
        "input": "b" if before else "a",
    }
    assert warning["detail"].startswith("South Sudan is left out, because its level of place")
