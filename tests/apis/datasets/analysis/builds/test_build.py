"""The derived build's facts (`build.derived_facts`) over frames the engine computed, and the
continuations a derived build reads from the versions under its inputs
(`build.input_continuations`)."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pyarrow.compute as pc
import pytest

from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_apis.datasets.analysis.builds import build
from dfo_apis.datasets.analysis.builds.build import (
    Recorded,
    StoredVersions,
    derived_facts,
    half_start,
    input_continuations,
    resolution,
)
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.doors.worker.step_refusals import step_refusal_detail
from dfo_apis.datasets.serving.builds.version_id import derived_version_id
from dfo_apis.stores.database.v2_versions import Lineage, RecordedFile
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _canonical as canonical_definition,
)
from tests.apis.datasets.analysis.builds.test_tree import _Frames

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
        continuing=(_ESTIMATED,),
    )

    assert facts["series_total"] == facts["coverage"]["series"] == 1
    # Stored facts carry their format; route 10 renders the inputs from the version row.
    assert facts["facts_format"] == 1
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
    )

    assert facts["resolved_periods"] == resolved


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
    recorded = Recorded.of(_RECORDED)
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
        return SimpleNamespace(dataset_id=self.dataset_id, version_id=version_id, inputs={})

    def rows(self, version: Any) -> int:
        return len(self.flows)

    def root_frame(self, version: Any, *, groupby: Any) -> Any:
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
        store=cast(Any, None),
        reads={},
        enrichment=cast(Any, None),
        groupby_index=current_release().views.code_index,
    )
    # `reading` copies the source by its dataclass fields, which these are not.
    _Flows.roles, _Flows.flows, _Flows.dataset_id = roles, flows, dataset_id
    return source


def _lines(roles: tuple[str, ...]) -> dict[str, Lines]:
    return {"a": Lines(keys=frozenset(_WORDS[role] for role in roles), base=True)}


def _built(roles: tuple[str, ...], flows: list[_Row], *steps: dict) -> tuple[dict, list[dict]]:
    """The figure of each row `steps` gives over `flows` as a derived build computes it, by the
    row's members and period, and the build's warnings."""
    definition = canonical_definition(
        {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": list(steps)}
    )
    request = derived_request(
        definition,
        versions={"a": _A},
        lines=_lines(roles),
    )
    source = flow_source(roles, flows).reading(definition)
    computed = compute_analysis(request, source=source, memberships=source.memberships)
    frame = computed.evaluation.frame
    keys = [name for name in (*_WORDS, "time_period") if name in frame.columns]
    figures = {
        tuple(row[key] for key in keys): pytest.approx(row["value"])
        for row in frame.table.to_pylist()
    }
    warnings = build.left_out_warnings(
        build.parties_left_out(computed.evaluation.steps), definition=definition, fields={}
    )
    return figures, warnings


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
    ("roles", "flows", "steps", "named"),
    [
        (_PROVIDER, _in_2020(DACOfficialDonors=30.0, country_DEU=3.0), [_sum()], "30"),
        # The index declares no members of the EU total.
        (_PROVIDER, _in_2020(DACEUMembers=30.0, country_DEU=3.0), [_sum()], "is 30, and"),
        (
            _PROVIDER,
            _in_2020(DACCountriesTotal=100.0, country_DEU=3.0, country_FRA=1.0),
            [_sum(operation="mean")],
            "DACCountriesTotal is a group total beside country/DEU",
        ),
        # A mean of 41, a max of 100 and a min over the same rows each read the total as a donor.
        *(
            (
                _FLOW,
                [
                    ("DACCountriesTotal", "country/NGA", "2020", 100.0),
                    ("InternationalDevelopmentAssociation", "country/NGA", "2020", 20.0),
                    ("ArcusFoundation", "country/NGA", "2020", 3.0),
                ],
                [_sum("recipient", operation=operation)],
                "DACCountriesTotal is a group total beside ArcusFoundation",
            )
            for operation in ("mean", "max", "min")
        ),
        # Nigeria has only the total, and the mean also takes in Germany's figure for Kenya.
        (
            _FLOW,
            [
                ("DACCountriesTotal", "country/NGA", "2020", 10.0),
                ("country/DEU", "country/KEN", "2020", 3.0),
            ],
            [_sum(operation="mean")],
            "DACCountriesTotal is a group total beside country/DEU",
        ),
        (
            _PROVIDER,
            _in_2020(DACCountriesTotal=10.0, country_ROU=4.0),
            [_sum()],
            "country/ROU is 4",
        ),
        (_PROVIDER, _in_2020(country_ZZZ=30.0, country_DEU=3.0), [_sum()], "country/ZZZ"),
        (
            _FLOW,
            [
                ("DACCountriesTotal", "country/KEN", "2020", 10.0),
                ("country/DEU", "DACAfrica", "2020", 4.0),
            ],
            [_sum()],
            "DACCountriesTotal",
        ),
        *(
            (
                ("financingExtender", *_FLOW),
                [
                    ("country/FRA", "DACCountriesTotal", "country/KEN", "2020", 10.0),
                    (extender, "country/DEU", "DACAfrica", "2020", 4.0),
                ],
                [_sum()],
                "may include the same amounts as",
            )
            for extender in ("country/FRA", "DACCountriesTotal")
        ),
        (
            _FLOW,
            [
                ("DACOfficialDonors", "country/KEN", "2020", 30.0),
                ("country/DEU", "country/KEN", "2020", 3.0),
                ("country/DEU", "country/NGA", "2020", 4.0),
            ],
            [_sum("recipient"), _top("t")],
            "DACOfficialDonors",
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
        "a-party-of-no-known-kind",
        "totals-that-cross-on-two-roles",
        "totals-that-cross-on-two-of-three-roles",
        "totals-that-cross-on-three-roles",
        "a-sum-under-a-rank",
    ],
)
def test_a_step_refuses_a_total_its_members_may_be_counted_in(roles, flows, steps, named):
    with pytest.raises(AnalysisRefused) as refused:
        _built(roles, flows, *steps)

    assert refused.value.code is RefusalCode.PLACE_LEVELS_MIXED
    assert refused.value.verb == "aggregate"
    detail = step_refusal_detail(refused.value, {"steps": steps}, lines=_lines(roles))
    assert named in detail
    assert "filter step on provider" in detail
    # An input that does not name provider has no such column to filter on.
    unnamed = step_refusal_detail(
        refused.value, {"steps": steps}, lines={"a": Lines(keys=frozenset())}
    )
    assert "provider to open_roles in the definition of the input a" in unnamed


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


def test_a_refusal_gives_a_name_with_its_id_once():
    with pytest.raises(AnalysisRefused) as refused:
        _built(_PROVIDER, _in_2020(DACOfficialDonors=30.0, country_DEU=3.0), _sum())
    names = {"DACOfficialDonors": "Official donors", "country/DEU": "Germany"}

    detail = step_refusal_detail(
        refused.value, {"steps": [_sum()]}, lines=_lines(_PROVIDER), labels=lambda _refs: names
    )

    assert detail.count("DACOfficialDonors") == detail.count("country/DEU") == 1
    assert detail.count("Official donors") > 1
    assert "Germany (country/DEU)" in detail


@pytest.mark.parametrize(
    ("total", "body"),
    [
        ("DACEasternAfrica", "EastAfricanCommunity"),
        ("DACSouthAndCentralAsia", "IndusBasinDevelopmentFund"),
    ],
)
def test_a_regional_body_beside_the_total_that_counts_it_is_refused(total, body):
    with pytest.raises(AnalysisRefused) as refused:
        _built(_RECIPIENT, [(total, "1990", 10.0), (body, "1990", 4.0)], _sum())

    assert (refused.value.refusal.fix["total"], refused.value.refusal.fix["members_known"]) == (
        total,
        True,
    )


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
        counted = frozenset().union(*(build.total_members(index, total) or () for total in totals))
        assert countries <= counted


def test_two_sums_that_share_a_party_are_not_added():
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
    figures, _ = _built(("financingProvider",), flows, *german, *british, both)
    assert list(figures.values()) == [5.0]
    with pytest.raises(AnalysisRefused) as refused:
        _built(("financingProvider",), flows, *german, *kept("other", "DACCountriesTotal"), both)
    assert refused.value.refusal.fix["amounts_of"] == ["DACCountriesTotal", "country/DEU"]
    assert refused.value.refusal.fix["shared_member"] == "country/DEU"


def test_a_total_is_not_added_to_the_sum_of_members_that_equals_it():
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

    with pytest.raises(AnalysisRefused) as refused:
        _built(_PROVIDER, flows, *steps)

    assert refused.value.code is RefusalCode.PLACE_LEVELS_MIXED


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
