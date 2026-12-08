"""How much of a partial year an opted-in frame records as reported
(`IncompleteAfter.reported_share`, `dfo_data_tools.materialise.frames.reported_share`), and the projected and
partial entries a collapse and a composite keep (`manifest.collapsed_incomplete_after`,
`SeriesStatisticsSink`'s `component_of`)."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pyarrow as pa
import pytest

from dfo_analysis_engine.vocabulary.sums import ExactTotal, summed_total
from dfo_apis.datasets.versions.manifests.coverage import (
    collapsed_incomplete_after,
    incomplete_after,
)
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.frames.reported_share import (
    FoldTooLargeError,
    YearTotals,
    YearTotalsFold,
    fold_observations,
    reported_share,
)
from dfo_data_tools.materialise.frames.statistics import (
    SeriesFigures,
    SeriesStatisticsSink,
    StatusFigures,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.run.request import MaterialisationResult
from dfo_data_tools.materialise.run.served_rows import elected_entities
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from tests._group_order import reverse_group_by
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.test_elected_year import _AID as _ELECTED_AID
from tests.apis.datasets.test_elected_year import (
    _ALL_REPORT_2025,
    _MALAWI,
    Held,
    _donors,
    _index,
    _Rig,
)
from tests.apis.datasets.versions.manifests.test_incomplete_after import _DAC2A as _DAC2A_NODE
from tests.apis.datasets.versions.manifests.test_incomplete_after import _source_as
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    dev_provenance_nodes,
    documenting,
)

_DAC2A = "provenance/OECDDAC2A"
_IDS = "provenance/WorldBankInternationalDebtStatistics"
_COMPOSITE = "provenance/DebtComposite"
_AID = "dcid:Amount_Aid"
_DEBT = "dcid:Amount_Debt"
_SHARE_OF_GNI = "dcid:Percent_Aid_GNI"


def _row(
    stat_var: str,
    recipient: str,
    year: int,
    value: float,
    *,
    unit: str = "USDollar",
    provenance: str = _DAC2A,
    method: str | None = None,
) -> dict[str, object]:
    return {
        "stat_var": stat_var,
        "recipient": recipient,
        "time_period": str(year),
        "value": value,
        "unit": unit,
        "measurementMethod": method,
        "provenance": provenance,
    }


def _minted(rows: list[dict[str, object]], *, components: tuple[object, ...] = ()) -> object:
    """The record a mint over `rows`, read whole before any window cut, stores under a
    catalogue marking DAC2A's 2025 partial."""
    frame = build_frame(role_keys=("recipient",), rows=rows)
    component_of = {
        ref.removeprefix("dcid:"): cast(str, component["provenance"])
        for component in cast("tuple[Mapping[str, object], ...]", components)
        for ref in cast("list[str]", component["stat_vars"])
    }
    sink = SeriesStatisticsSink(continuing=(), component_of=component_of)
    sink.write(compute_series_statistics_table(frame))
    fold = YearTotalsFold(component_of=component_of)
    fold.add(frame.table)
    result = cast(
        "MaterialisationResult",
        SimpleNamespace(
            trace=SimpleNamespace(components=components),
            series_statistics=sink.finish(),
            year_totals=fold.totals,
        ),
    )
    arcs = dev_provenance_nodes()[_DAC2A]
    catalogue = documenting({_DAC2A: arcs, _IDS: {}, _COMPOSITE: {}})
    with bound_catalogue(catalogue):
        judged = incomplete_after(result)
    assert judged is not None
    return judged.entries


@pytest.mark.parametrize(
    ("rows", "share"),
    [
        pytest.param(
            [
                _row(_AID, "MWI", 2024, 600.0),
                _row(_AID, "MWI", 2025, 1.0),
                _row(_AID, "KEN", 2024, 400.0),
                # A series new in 2025 adds to the reported value.
                _row(_AID, "TZA", 2025, 50.0),
            ],
            {"basis": "value", "share": 0.051, "against": 2024},
            id="a-currency-measure-shares-by-value",
        ),
        pytest.param(
            [
                _row(_AID, "MWI", 2024, 1_000_000.0),
                _row(_AID, "KEN", 2024, 276_000.0),
                # The only 2025 row is from a series with no 2024 row.
                _row(_AID, "TZA", 2025, 28_754.0),
            ],
            {"basis": "value", "share": 28_754 / 1_276_000, "against": 2024},
            id="a-partial-year-of-new-series-alone-is-not-zero",
        ),
        pytest.param(
            [
                _row(_SHARE_OF_GNI, recipient, 2024, 0.5, unit="Percent")
                for recipient in ("MWI", "KEN", "TZA", "UGA")
            ]
            + [_row(_SHARE_OF_GNI, "MWI", 2025, 0.7, unit="Percent")],
            {"basis": "series", "share": 0.25, "against": 2024},
            id="any-other-measure-shares-by-series",
        ),
    ],
)
def test_a_partial_entry_states_how_much_of_its_year_is_reported(
    rows: list[dict[str, object]], share: dict[str, object]
) -> None:
    (entry,) = cast("list[dict[str, object]]", _minted(rows))

    assert entry["status"] == "partial"
    assert entry["partial_period"] == "2025"
    assert entry["reported_share"] == pytest.approx(share)


@pytest.mark.parametrize(
    ("rows", "share"),
    [
        pytest.param(
            [_row(_AID, "MWI", 2024, -100.0), _row(_AID, "MWI", 2025, 40.0)],
            None,
            id="a-prior-year-summing-below-zero-states-no-share",
        ),
        pytest.param(
            [_row(_AID, "MWI", 2024, 100.0), _row(_AID, "MWI", 2025, -40.0)],
            None,
            id="a-partial-year-summing-below-zero-states-no-share",
        ),
        pytest.param(
            [_row(_AID, "MWI", 2024, 100.0), _row(_AID, "MWI", 2025, 150.0)],
            {"basis": "value", "share": 1.5, "against": 2024},
            id="a-partial-year-above-the-prior-year-states-a-share-above-one",
        ),
        pytest.param(
            [
                _row(_AID, "MWI", 2024, 100.0),
                _row(_AID, "MWI", 2025, 1.0e308),
                _row(_AID, "KEN", 2025, 1.0e308),
            ],
            None,
            id="a-partial-year-past-the-float-range-states-no-share",
        ),
        pytest.param(
            [
                _row(_AID, "MWI", 2024, 1.0e308),
                _row(_AID, "KEN", 2024, 1.0e308),
                _row(_AID, "MWI", 2025, 1.0),
            ],
            None,
            id="a-prior-year-past-the-float-range-states-no-share",
        ),
    ],
)
def test_a_value_share_states_only_a_meaningful_ratio(
    rows: list[dict[str, object]], share: dict[str, object] | None
) -> None:
    (entry,) = cast("list[dict[str, object]]", _minted(rows))

    assert entry["status"] == "partial"
    if share is None:
        assert "reported_share" not in entry
    else:
        assert entry["reported_share"] == pytest.approx(share)


def test_a_year_total_that_is_nan_states_no_share() -> None:
    """A raw observation can carry NaN past `build_frame`'s check (`fold_observations`), and
    its year's total is NaN, which no share states."""
    totals = YearTotals(series={2024: 1, 2025: 1})
    totals.value[2024] = ExactTotal()
    totals.value[2024].add(100.0)
    totals.value[2025] = ExactTotal()
    totals.value[2025].add(math.nan)

    assert reported_share([totals], year=2025) is None


def test_a_table_past_the_exact_sum_bound_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("dfo_data_tools.materialise.frames.reported_share._MAX_FOLD_ROWS", 2)
    fold = YearTotalsFold()
    fold.add(build_frame(role_keys=("recipient",), rows=[_row(_AID, "MWI", 2024, 1.0)]).table)

    rows = [_row(_AID, recipient, 2024, 1.0) for recipient in ("MWI", "KEN")]
    with pytest.raises(FoldTooLargeError):
        fold.add(build_frame(role_keys=("recipient",), rows=rows).table)


def test_observations_past_the_exact_sum_bound_cap_their_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("dfo_data_tools.materialise.frames.reported_share._MAX_FOLD_ROWS", 2)
    rows = pa.table(
        {
            "recipient": ["MWI", "KEN"],
            "provenance": [_DAC2A, _IDS],
            "unit": ["USDollar", "USDollar"],
            "measurementMethod": [None, None],
            "TIME_PERIOD": ["2024", "2024"],
            "OBS_VALUE": ["1", "2"],
        }
    )

    totals = fold_observations(rows, stat_var=_AID, roles=["recipient"])

    assert {pair: held.capped for pair, held in totals.items()} == {
        (_DAC2A, _AID): True,
        (_IDS, _AID): True,
    }


def test_a_partial_entry_with_no_prior_year_states_no_share() -> None:
    (entry,) = cast("list[dict[str, object]]", _minted([_row(_AID, "MWI", 2025, 1.0)]))

    assert entry["status"] == "partial"
    assert "reported_share" not in entry


def test_an_opted_in_composite_records_its_ids_component_s_projections() -> None:
    """Every row of a composite carries the composite's provenance, so its projected rows are
    judged by the component serving their variable."""
    rows = [_row(_DEBT, "MWI", year, 10.0, provenance=_COMPOSITE) for year in (2024, 2025)] + [
        _row(_DEBT, "MWI", year, 12.0, provenance=_COMPOSITE, method="Estimated")
        for year in (2026, 2027)
    ]
    components = ({"provenance": _IDS, "stat_vars": [_DEBT]},)

    entries = _minted(rows, components=components)

    assert entries == [
        {
            "provenance": _COMPOSITE,
            "stat_vars": [_DEBT],
            "source": _IDS,
            "status": "projected",
            "partial_period": "2026",
        }
    ]


_SUMMED = "dcid:spec_summed"


def _collapsed(raw: list[dict[str, object]], *, provenance: str) -> object:
    """The record of a groupby sum over a version storing `raw`, its rows reaching 2027."""
    figures = SeriesFigures(
        series=1,
        span=None,
        grain=None,
        latest_period=None,
        series_reaching_latest=None,
        entities_by_role=(),
        by_source_unit=(),
        status=StatusFigures(estimated=None, provisional=None),
        latest_by_source={(provenance, _SUMMED): "2027"},
    )
    return collapsed_incomplete_after(raw, figures)


def test_a_groupby_sum_over_an_ids_frame_keeps_its_projected_entry() -> None:
    raw: list[dict[str, object]] = [
        {
            "provenance": _IDS,
            "stat_vars": [_DEBT],
            "source": _IDS,
            "status": "projected",
            "partial_period": "2026",
        }
    ]

    assert _collapsed(raw, provenance=_IDS) == [{**raw[0], "stat_vars": [_SUMMED]}]


@pytest.mark.parametrize(
    ("share", "kept"),
    [
        pytest.param({"basis": "value", "share": 0.001, "against": 2024}, True, id="value"),
        pytest.param({"basis": "series", "share": 0.25, "against": 2024}, False, id="series"),
    ],
)
def test_a_groupby_sum_keeps_a_value_share_and_drops_a_series_share(
    share: dict[str, object], kept: bool
) -> None:
    raw: list[dict[str, object]] = [
        {
            "provenance": _DAC2A,
            "stat_vars": [_AID],
            "source": _DAC2A,
            "status": "partial",
            "partial_period": "2025",
            "reported_share": share,
        }
    ]

    (entry,) = cast("list[dict[str, object]]", _collapsed(raw, provenance=_DAC2A))

    assert entry["status"] == "partial"
    assert entry.get("reported_share") == (share if kept else None)


@pytest.mark.parametrize(
    ("window", "indexed"),
    [
        pytest.param(
            RequestedWindow(
                kind="range", start_year=2025, end_year=2025, include=frozenset({"partial"})
            ),
            _MALAWI,
            id="a-range-of-the-partial-year-alone",
        ),
        pytest.param(
            RequestedWindow(kind="latest", include=frozenset({"partial"})),
            _ALL_REPORT_2025,
            id="a-latest-read-electing-the-partial-year",
        ),
    ],
)
def test_a_mint_of_the_partial_year_counts_it_against_the_year_before(
    version_store: FakeVersionRecordDatasetStore,
    window: RequestedWindow,
    indexed: Held,
) -> None:
    """Two of the eight donors reporting 2024 have reported 2025, each a value of 1, so a
    quarter of 2024's value is in. A `latest` read counts its 2024 rows from a read of that
    year alone, in one currency, so by value too. The frame still holds 2025 alone."""
    rig = _Rig(version_store, indexed={_ELECTED_AID: indexed}, live={_ELECTED_AID: _MALAWI})

    with bound_catalogue(_source_as(_DAC2A_NODE)):
        minted, _ = rig.mint(window)

    assert minted.coverage.window is not None
    assert (minted.coverage.window["start_year"], minted.coverage.window["end_year"]) == (
        2025,
        2025,
    )
    stored = rig.deps.snapshot_reader.read_version(rig.stored.spec_id, minted.content_version)
    assert stored is not None
    (entry,) = cast("list[dict[str, object]]", stored.facts.incomplete_after)
    assert entry["status"] == "partial"
    assert entry["reported_share"] == {"basis": "value", "share": 0.25, "against": 2024}


def test_a_latest_mint_opting_in_records_the_partial_year_it_serves_as_elected(
    version_store: FakeVersionRecordDatasetStore,
) -> None:
    """The year coverage a latest mint stores counts the years its read serves, so a read
    opting in to 2025 states 2025 as its elected year and newest recent year."""
    rig = _Rig(version_store, indexed={_ELECTED_AID: _ALL_REPORT_2025})

    with bound_catalogue(_source_as(_DAC2A_NODE)):
        rig.mint(RequestedWindow(kind="latest", include=frozenset({"partial"})))

    coverage = rig.stored_coverage()
    assert coverage["elected_year"] == 2025
    recent = cast("list[dict[str, object]]", coverage["recent_years"])
    assert recent[0]["year"] == 2025


@pytest.mark.parametrize(
    ("include", "donors"),
    [
        pytest.param(frozenset(), 8, id="held-back"),
        pytest.param(frozenset({"partial"}), 9, id="opted-in"),
    ],
)
def test_the_entities_a_latest_election_counts_follow_its_opt_in(
    include: frozenset[str], donors: int
) -> None:
    """A ninth donor holds 2025 alone, the partial year, so only a read opting in to it
    counts that donor's series."""
    held: Held = {**_donors(8, years=range(2021, 2025)), **_donors(1, years=(2025,), first=9)}
    rig = _Rig(FakeVersionRecordDatasetStore(), indexed={_ELECTED_AID: held})
    request = replace(
        rig.requests[_ELECTED_AID], window=RequestedWindow(kind="latest", include=include)
    )

    with bound_catalogue(_source_as(_DAC2A_NODE)):
        counted = elected_entities(
            request, "financingProvider", coverage=_index({_ELECTED_AID: held}), facet_ids=["usd"]
        )

    assert len(counted) == donors


# Three addends whose correctly rounded sum differs from a running sum's, and three whose
# running sum leaves the float range though their sum does not.
_ROUNDING = (5.926880003233989e17, 1.4414813738793696e17, -3.6632918424475025e-20)
_OVERFLOWING = (1e308, 1e308, -1e308)


def _drawn(rng: random.Random) -> float:
    return rng.choice(
        [
            rng.uniform(-1e6, 1e6) * 10.0 ** rng.randint(-30, 30),
            rng.choice((5e-324, -5e-324, 2.2250738585072014e-308, 0.0, -0.0, 1e308, -1e308)),
        ]
    )


@pytest.mark.parametrize(
    "values_2025",
    [
        pytest.param(_ROUNDING, id="rounding"),
        pytest.param(_OVERFLOWING, id="overflowing"),
        *(
            pytest.param(tuple(_drawn(random.Random(seed)) for _ in range(9)), id=f"seed-{seed}")
            for seed in range(4)
        ),
    ],
)
def test_a_value_share_totals_each_year_by_the_one_sum_rule(
    values_2025: tuple[float, ...],
) -> None:
    """A year's value folds over several tables and two variables of one provenance, and
    its total is `summed_total` of every value, rounded once, whatever the split."""
    recipients = [f"R{index}" for index in range(len(values_2025))]
    rows_2025 = [
        _row(_AID if index % 2 else _DEBT, recipient, 2025, value)
        for index, (recipient, value) in enumerate(zip(recipients, values_2025, strict=True))
    ]
    rows_2024 = [_row(_AID, "MWI", 2024, 3.0), _row(_DEBT, "MWI", 2024, 4.0)]
    fold = YearTotalsFold()
    tables = [rows_2024, *(rows_2025[start : start + 2] for start in range(0, len(rows_2025), 2))]
    for rows in tables:
        fold.add(build_frame(role_keys=("recipient",), rows=rows).table)

    totals = list(fold.totals.values())
    assert len(totals) == 2
    figure = reported_share(totals, year=2025)

    expected = summed_total(values_2025) / summed_total((3.0, 4.0))
    if not math.isfinite(summed_total(values_2025)) or summed_total(values_2025) < 0:
        assert figure is None
    else:
        assert figure is not None
        assert repr(figure.share) == repr(expected)


def test_year_totals_do_not_follow_arrow_group_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pairs enter the fold in first-row order whatever order Arrow's `group_by` gives
    its groups in, and their year totals are the same."""
    rows = [
        _row(_AID, "MWI", 2024, 0.1, provenance=_IDS),
        _row(_AID, "KEN", 2024, 0.2, provenance=_IDS),
        _row(_AID, "TZA", 2024, 0.3, provenance=_IDS),
        _row(_AID, "MWI", 2024, 1.0),
    ]
    table = build_frame(role_keys=("recipient",), rows=rows).table
    arrow_order = YearTotalsFold()
    arrow_order.add(table)

    reverse_group_by(monkeypatch)
    reversed_order = YearTotalsFold()
    reversed_order.add(table)

    assert list(arrow_order.totals) == [(_IDS, _AID), (_DAC2A, _AID)]
    assert list(reversed_order.totals) == list(arrow_order.totals)
    assert reversed_order.totals == arrow_order.totals
