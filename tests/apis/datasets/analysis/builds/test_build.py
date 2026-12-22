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
from dfo_apis.datasets.serving.builds.version_id import derived_version_id
from dfo_apis.stores.database.v2_versions import Lineage, RecordedFile
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from tests.apis.datasets._frame_chunks import frame_of_rows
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


class _Providers(StoredVersions):
    """`StoredVersions` whose one version holds what each of `amounts` gave in 2020, in DAC2a."""

    amounts: dict[str, float]

    def version(self, version_id: str) -> Any:
        return SimpleNamespace(dataset_id=_A.dataset_id, version_id=version_id)

    def rows(self, version: Any) -> int:
        return len(self.amounts)

    def root_frame(self, version: Any, *, groupby: Any) -> Any:
        return frame_of_rows(
            ("stat_var", "financingProvider", "time_period", "value", "provenance", "unit"),
            [
                ("dcid:SV", provider, "2020", value, "provenance/OECDDAC2A", "USD")
                for provider, value in self.amounts.items()
            ],
        )


def _sum_by_period(monkeypatch: pytest.MonkeyPatch, amounts: dict[str, float]) -> list[float]:
    """The sum by period a derived build computes over `amounts` by provider."""
    monkeypatch.setattr(_Providers, "amounts", amounts, raising=False)
    step = {"as": "t", "op": "aggregate", "input": "a", "by": ["period"], "operation": "sum"}
    definition = {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": [step]}
    source = _Providers(
        store=cast(Any, None),
        reads={},
        enrichment=cast(Any, None),
        groupby_index=current_release().views.code_index,
    )
    request = derived_request(
        definition,
        versions={"a": _A},
        lines={"a": Lines(keys=frozenset({"provider"}), base=True)},
    )
    computed = compute_analysis(request, source=source.reading(definition))
    return [row["value"] for row in computed.evaluation.frame.table.to_pylist()]


@pytest.mark.parametrize(
    ("amounts", "total"),
    [
        ({"country/DEU": 3.0, "country/FRA": 2.0}, 5.0),
        ({"DACOfficialDonors": 30.0, "DACPrivateDonors": 4.0}, 34.0),
        ({"DACOfficialDonors": 30.0, "ArcusFoundation": 1.0}, 31.0),
    ],
    ids=["members", "two-whole-totals", "a-whole-total-beside-a-member-of-another-class"],
)
def test_a_sum_by_period_adds_providers_no_other_one_includes(monkeypatch, amounts, total):
    assert _sum_by_period(monkeypatch, amounts) == [total]


def test_a_sum_by_period_refuses_a_whole_total_beside_its_member(monkeypatch):
    with pytest.raises(AnalysisRefused) as refused:
        _sum_by_period(monkeypatch, {"DACOfficialDonors": 30.0, "country/DEU": 3.0})

    assert refused.value.code is RefusalCode.PLACE_LEVELS_MIXED
