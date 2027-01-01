"""`LATEST` windows on the single, collection, group and preview fetch paths, and the read of the
year a `latest` window elects.
"""

from __future__ import annotations

from collections.abc import Callable

import httpx
import pyarrow as pa
import pytest

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.facets.candidates import FacetBinding
from dfo_data_tools.materialise.frames import observation_rows
from dfo_data_tools.materialise.run import group_generation
from dfo_data_tools.materialise.run.generation import (
    ShapeChunk,
    _chunk_time_period,
    require_pinned_period,
)
from dfo_data_tools.materialise.run.pipeline import (
    materialise_group,
    materialise_preview,
    materialise_spec,
)
from dfo_data_tools.materialise.run.request import (
    MaterialisationRequest,
    MaterialisationResult,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    PinnedPeriodGoneError,
    UpstreamVersionChangedError,
)
from dfo_data_tools.materialise.vocabulary.window import RecordedRead, RequestedWindow
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.materialise.conftest import FakeGraphReader, only_chunk

_BASE_URL = "https://datacommons.one.org/core/api"
_STAT_VAR_A = "dcid:LatestWindowMemberA"
_STAT_VAR_B = "dcid:LatestWindowMemberB"
_BARE_A = "LatestWindowMemberA"
_BARE_B = "LatestWindowMemberB"


_BOUND_FACETS = {
    "provenance": FacetBinding(state="bound", ref="OECD_DAC2A"),
    "measurementMethod": FacetBinding(state="bound", ref="GrantEquivalent"),
    "unit": FacetBinding(state="bound", ref="USD"),
}

_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)


def _facet(facet_id: str) -> Facet:
    return Facet(
        facet_id=facet_id,
        provenance_id="OECD_DAC2A",
        measurement_method="GrantEquivalent",
        unit="USD",
        obs_count=1,
        earliest_date="2015",
        latest_date="2017",
    )


def _row(*, stat_var: str, recipient: str, year: str, value: str, facet_id: str = "facet1") -> str:
    return (
        f"dataflow,DC:DF_OBS(1.0.0),I,{stat_var},{recipient},USD,GrantEquivalent,"
        f"NotApplicable,OECD_DAC2A,{year},{value},,{facet_id}\r\n"
    )


def _request(*, stat_var: str, recipient: str, window: RequestedWindow) -> MaterialisationRequest:
    return MaterialisationRequest(
        stat_var=stat_var,
        role_bindings={"recipient": [recipient]},
        declared_roles=("recipient",),
        facet_bindings=_BOUND_FACETS,
        window=window,
    )


def _is_data_fetch(request: httpx.Request) -> bool:
    return "c[facetId]" in request.url.params


def _coverage_for(entries: list[tuple[str, str]], *, facet_id: str = "facet1") -> CoverageIndex:
    bare_stat_vars = {bare for bare, _ in entries}
    role_names = {bare: RoleNames(donor="donor", recipient="recipient") for bare in bare_stat_vars}
    facet_metadata = {
        facet_id: FacetMetadata(
            provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
        )
    }
    rows = [
        (bare, facet_id, "country/DONOR", recipient, [2015, 2016, 2017])
        for bare, recipient in entries
    ]
    return build_coverage_index(rows, role_names=role_names, facet_metadata=facet_metadata)


def _recording_sdmx(csv_body: str) -> tuple[SdmxClient, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            text=csv_body,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    return SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler)), requests


def test_single_member_latest_window_sends_time_period_latest():
    csv_body = _CSV_HEADER + _row(
        stat_var=_BARE_A, recipient="country/TGO", year="2017", value="1000"
    )
    sdmx, requests = _recording_sdmx(csv_body)
    graph = FakeGraphReader(facets={(_BARE_A, "country/TGO"): [_facet("facet1")]})
    coverage = _coverage_for([(_BARE_A, "country/TGO")])

    materialise_spec(
        _request(
            stat_var=_STAT_VAR_A, recipient="country/TGO", window=RequestedWindow(kind="latest")
        ),
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )

    assert len(requests) == 1
    fetch_requests = [r for r in requests if _is_data_fetch(r)]
    assert len(fetch_requests) == 1
    assert fetch_requests[0].url.params.get("c[TIME_PERIOD]") == "LATEST"


def test_single_member_non_latest_window_omits_time_period():
    csv_body = _CSV_HEADER + _row(
        stat_var=_BARE_A, recipient="country/TGO", year="2017", value="1000"
    )
    sdmx, requests = _recording_sdmx(csv_body)
    graph = FakeGraphReader(facets={(_BARE_A, "country/TGO"): [_facet("facet1")]})
    coverage = _coverage_for([(_BARE_A, "country/TGO")])

    materialise_spec(
        _request(stat_var=_STAT_VAR_A, recipient="country/TGO", window=RequestedWindow(kind="all")),
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )

    assert len(requests) == 1
    fetch_requests = [r for r in requests if _is_data_fetch(r)]
    assert len(fetch_requests) == 1
    assert "c[TIME_PERIOD]" not in fetch_requests[0].url.params


def test_single_member_latest_window_blank_value_at_latest_period_serves_no_row():
    csv_body = (
        _CSV_HEADER
        + _row(stat_var=_BARE_A, recipient="country/TGO", year="2015", value="1000")
        + _row(stat_var=_BARE_A, recipient="country/TGO", year="2016", value="2000")
        + _row(stat_var=_BARE_A, recipient="country/TGO", year="2017", value="")
    )
    sdmx, requests = _recording_sdmx(csv_body)
    graph = FakeGraphReader(facets={(_BARE_A, "country/TGO"): [_facet("facet1")]})
    coverage = _coverage_for([(_BARE_A, "country/TGO")])

    result = materialise_spec(
        _request(
            stat_var=_STAT_VAR_A, recipient="country/TGO", window=RequestedWindow(kind="latest")
        ),
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )

    assert requests[0].url.params.get("c[TIME_PERIOD]") == "LATEST"
    assert only_chunk(result).rows == ()
    assert result.coverage.rows == 0
    assert {w["code"] for w in result.warnings} == {"empty_result"}


def test_group_member_time_period_matches_each_members_own_window_kind():
    def handler(request: httpx.Request) -> httpx.Response:
        variables = str(request.url.params.get("c[variableMeasured]"))
        if variables == _BARE_A:
            body = _CSV_HEADER + _row(
                stat_var=_BARE_A, recipient="country/KEN", year="2017", value="1000"
            )
        elif variables == _BARE_B:
            body = _CSV_HEADER + _row(
                stat_var=_BARE_B, recipient="country/TGO", year="2016", value="2000"
            )
        else:
            raise AssertionError(f"unexpected c[variableMeasured]={variables!r}")
        return httpx.Response(
            200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )

    requests: list[httpx.Request] = []

    def recording_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    sdmx = SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(recording_handler))
    graph = FakeGraphReader(
        facets={
            (_BARE_A, "country/KEN"): [_facet("facet1")],
            (_BARE_B, "country/TGO"): [_facet("facet1")],
        }
    )
    coverage = _coverage_for([(_BARE_A, "country/KEN"), (_BARE_B, "country/TGO")])

    materialise_group(
        [
            _request(
                stat_var=_STAT_VAR_A, recipient="country/KEN", window=RequestedWindow(kind="latest")
            ),
            _request(
                stat_var=_STAT_VAR_B, recipient="country/TGO", window=RequestedWindow(kind="all")
            ),
        ],
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )

    assert len(requests) == 2
    fetch_requests = [r for r in requests if _is_data_fetch(r)]
    assert len(fetch_requests) == 2
    by_variables = {str(r.url.params.get("c[variableMeasured]")): r for r in fetch_requests}
    assert by_variables[_BARE_A].url.params.get("c[TIME_PERIOD]") == "2017"
    assert "c[TIME_PERIOD]" not in by_variables[_BARE_B].url.params


def test_preview_time_period_matches_the_requests_own_window_kind():
    csv_body = _CSV_HEADER + _row(
        stat_var=_BARE_A, recipient="country/TGO", year="2017", value="1000"
    )

    coverage = _coverage_for([(_BARE_A, "country/TGO")])

    sdmx_latest, requests_latest = _recording_sdmx(csv_body)
    graph_latest = FakeGraphReader(facets={(_BARE_A, "country/TGO"): [_facet("facet1")]})
    materialise_preview(
        _request(
            stat_var=_STAT_VAR_A, recipient="country/TGO", window=RequestedWindow(kind="latest")
        ),
        sdmx=sdmx_latest,
        graph=graph_latest,
        coverage=coverage,
        limit=100,
    )
    fetch_latest = [r for r in requests_latest if _is_data_fetch(r)]
    assert fetch_latest[0].url.params.get("c[TIME_PERIOD]") == "LATEST"

    sdmx_all, requests_all = _recording_sdmx(csv_body)
    graph_all = FakeGraphReader(facets={(_BARE_A, "country/TGO"): [_facet("facet1")]})
    materialise_preview(
        _request(stat_var=_STAT_VAR_A, recipient="country/TGO", window=RequestedWindow(kind="all")),
        sdmx=sdmx_all,
        graph=graph_all,
        coverage=coverage,
        limit=100,
    )
    fetch_all = [r for r in requests_all if _is_data_fetch(r)]
    assert "c[TIME_PERIOD]" not in fetch_all[0].url.params


_RECIPIENTS = tuple(f"country/R{i}" for i in range(1, 6))
_TO_2017 = ("2015", "2016", "2017")
_TO_2018 = (*_TO_2017, "2018")
# Two of five series reach 2018, under half of those holding 2017, so 2017 is elected.
_TWO_REACH_2018 = dict(
    zip(_RECIPIENTS, (_TO_2018, _TO_2018, _TO_2017, _TO_2017, _TO_2017), strict=True)
)


def _held_sdmx(
    held: dict[str, dict[str, tuple[str, ...]]],
) -> tuple[SdmxClient, list[tuple[str, str | None]]]:
    reads: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        period = params.get("c[TIME_PERIOD]")
        reads.append((params["c[variableMeasured]"], period))
        body = _CSV_HEADER
        for stat_var in params["c[variableMeasured]"].split(","):
            for recipient in params["c[recipient]"].split(","):
                periods = held[stat_var].get(recipient, ())
                if period == "LATEST":
                    periods = periods[-1:]
                elif period is not None:
                    periods = tuple(p for p in periods if p in period.split(","))
                for served in periods:
                    body += _row(stat_var=stat_var, recipient=recipient, year=served, value="1")
        return httpx.Response(
            200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )

    return SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler)), reads


def _served_latest(
    path: str,
    *,
    indexed: dict[str, tuple[str, ...]],
    live: dict[str, tuple[str, ...]],
    build_year: int | None = None,
    undispatched: tuple[str, ...] = (),
    recorded: RecordedRead | None = None,
) -> tuple[
    list[tuple[str, str]], list[tuple[str, str | None]], tuple[int | None, int | None, bool] | None
]:
    beside = {r: periods[:3] for r, periods in live.items()} if path == "group" else {}
    members = {_BARE_A: indexed} | ({_BARE_B: beside} if beside else {})
    coverage = build_coverage_index(
        [
            (bare, "facet1", "country/DONOR", recipient, [int(period[:4]) for period in periods])
            for bare, held in members.items()
            for recipient, periods in held.items()
        ]
        + [
            (_BARE_A, "facet2", "country/DONOR", recipient, [int(p) for p in undispatched])
            for recipient in _RECIPIENTS
            if undispatched
        ],
        role_names=dict.fromkeys(members, RoleNames(donor="donor", recipient="recipient")),
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A",
                measurement_method="GrantEquivalent",
                unit="USD",
                observation_period="P1Y",
            ),
            "facet2": FacetMetadata(
                provenance_id="OTHER_SOURCE", measurement_method="GrantEquivalent", unit="USD"
            ),
        },
        build_year=build_year,
    )
    sdmx, reads = _held_sdmx({_BARE_A: live, _BARE_B: beside})
    graph = FakeGraphReader(
        facets={(bare, r): [_facet("facet1")] for bare in members for r in _RECIPIENTS}
    )
    requests = [
        MaterialisationRequest(
            stat_var=f"dcid:{bare}",
            role_bindings={"recipient": list(_RECIPIENTS)},
            declared_roles=("recipient",),
            facet_bindings=_BOUND_FACETS,
            window=RequestedWindow(kind="latest", recorded=recorded),
        )
        for bare in members
    ]
    if path == "preview":
        preview = materialise_preview(
            requests[0], sdmx=sdmx, graph=graph, coverage=coverage, limit=100
        )
        frames, year = [preview.frame], None
    else:
        result = materialise_group(
            requests,
            sdmx=sdmx,
            graph=graph,
            parties={},
            materialiser_build="build-123",
            capability_version="cap-v1",
            coverage=coverage,
            member_concurrency=1,
        )
        latest = result.latest_years[_STAT_VAR_A]
        assert (latest.facet_ids, latest.omitted) == (("facet1",), ())
        frames, year = (
            list(result.frame_chunks()),
            (latest.elected, latest.served, latest.fell_back),
        )
        assert result.coverage.rows == sum(len(frame.rows) for frame in frames)
    served: list[tuple[str, str]] = []
    for frame in frames:
        stat_var, recipient, period = (
            frame.columns.index(name) for name in ("stat_var", "recipient", "time_period")
        )
        served.extend(
            (str(row[recipient]), str(row[period]))
            for row in frame.rows
            if row[stat_var] == _STAT_VAR_A
        )
    return sorted(served), reads, year


_PATHS = pytest.mark.parametrize("path", ["member", "group", "preview"])


def _variables(path: str) -> str:
    return f"{_BARE_A},{_BARE_B}" if path == "group" else _BARE_A


def _elected_reads(path: str, year: str) -> list[tuple[str, str | None]]:
    if path == "group":
        return [(_variables(path), year)]
    return [(_variables(path), "LATEST"), (_BARE_A, year)]


@_PATHS
def test_latest_makes_one_read_when_every_series_ends_at_the_elected_year(path: str):
    held = dict.fromkeys(_RECIPIENTS, _TO_2017)

    served, reads, year = _served_latest(path, indexed=held, live=held)

    assert reads == [(_variables(path), "2017" if path == "group" else "LATEST")]
    assert served == [(recipient, "2017") for recipient in _RECIPIENTS]
    assert year in (None, (2017, 2017, False))


@_PATHS
def test_latest_reads_the_elected_year_again_for_a_member_ending_after_it(path: str):
    served, reads, year = _served_latest(path, indexed=_TWO_REACH_2018, live=_TWO_REACH_2018)

    assert reads == _elected_reads(path, "2017")
    assert served == [(recipient, "2017") for recipient in _RECIPIENTS]
    assert year in (None, (2017, 2017, False))


@_PATHS
def test_latest_elects_over_the_facets_the_read_dispatches(path: str):
    served, reads, year = _served_latest(
        path, indexed=_TWO_REACH_2018, live=_TWO_REACH_2018, undispatched=_TO_2018
    )

    assert reads == _elected_reads(path, "2017")
    assert served == [(recipient, "2017") for recipient in _RECIPIENTS]
    assert year in (None, (2017, 2017, False))


@_PATHS
def test_latest_serves_the_newest_period_when_no_row_holds_the_elected_year(path: str):
    indexed = dict.fromkeys(_RECIPIENTS, _TO_2018)
    live = dict(
        zip(_RECIPIENTS, (_TO_2017, _TO_2017, _TO_2017, _TO_2017[:2], _TO_2017[:2]), strict=True)
    )

    served, reads, year = _served_latest(path, indexed=indexed, live=live)

    assert reads == (
        [(_variables(path), "2018"), (_variables(path), "LATEST"), (_variables(path), "2017")]
        if path == "group"
        else [(_variables(path), "LATEST")]
    )
    assert served == [(recipient, "2017") for recipient in _RECIPIENTS[:3]]
    assert year in (None, (2018, 2017, True))


@_PATHS
def test_latest_serves_the_elected_year_from_the_members_holding_it(path: str):
    live = dict(
        zip(_RECIPIENTS, (_TO_2018, _TO_2018, _TO_2017, _TO_2017[:2], _TO_2017[:2]), strict=True)
    )

    served, reads, year = _served_latest(path, indexed=_TWO_REACH_2018, live=live)

    assert reads == _elected_reads(path, "2017")
    assert served == [(recipient, "2017") for recipient in _RECIPIENTS[:3]]
    assert year in (None, (2017, 2017, False))


@_PATHS
def test_latest_serves_a_pinned_year_in_place_of_the_year_the_index_elects(path: str):
    held = dict.fromkeys(_RECIPIENTS, _TO_2018)

    served, reads, year = _served_latest(path, indexed=held, live=held, recorded=RecordedRead(2017))

    assert reads == _elected_reads(path, "2017")
    assert served == [(recipient, "2017") for recipient in _RECIPIENTS]
    assert year in (None, (2017, 2017, False))


_JAN_FEB = ("2017-01", "2017-02")


@_PATHS
def test_latest_asks_upstream_for_the_pinned_period_alone(path: str):
    held = dict.fromkeys(_RECIPIENTS, _JAN_FEB)

    served, reads, _year = _served_latest(
        path, indexed=held, live=held, recorded=RecordedRead(2017, ("2017-01",))
    )

    assert served == [(recipient, "2017-01") for recipient in _RECIPIENTS]
    assert {period for _variables, period in reads} == {"2017-01"}


@pytest.mark.parametrize("path", ["member", "group"])
def test_a_pinned_period_upstream_no_longer_holds_is_refused_not_replaced(path: str):
    held = dict.fromkeys(_RECIPIENTS, _JAN_FEB[1:])
    indexed = dict.fromkeys(_RECIPIENTS, _JAN_FEB)

    with pytest.raises(UpstreamVersionChangedError):
        _served_latest(path, indexed=indexed, live=held, recorded=RecordedRead(2017, ("2017-01",)))


def test_a_pinned_member_the_graph_holds_no_series_of_is_refused():
    sdmx, _requests = _recording_sdmx(_CSV_HEADER)
    graph = FakeGraphReader(facets={})
    coverage = _coverage_for([(_BARE_B, "country/TGO")])
    window = RequestedWindow(kind="latest", recorded=RecordedRead(2017, ("2017-01",)))

    with pytest.raises(UpstreamVersionChangedError):
        materialise_spec(
            _request(stat_var=_STAT_VAR_A, recipient="country/TGO", window=window),
            sdmx=sdmx,
            graph=graph,
            parties={},
            materialiser_build="build-123",
            capability_version="cap-v1",
            coverage=coverage,
        )


@pytest.mark.parametrize(("rows", "refused"), [(["2017-01"], True), ([], False)])
def test_a_member_the_recorded_version_served_nothing_of_is_refused_rows(
    rows: list[str], refused: bool
):
    window = RequestedWindow(kind="latest", recorded=RecordedRead(2017, served=False))
    request = _request(stat_var=_STAT_VAR_A, recipient="country/TGO", window=window)
    table = pa.table({"TIME_PERIOD": pa.array(rows, pa.string())})

    if refused:
        with pytest.raises(PinnedPeriodGoneError):
            require_pinned_period(request, table)
    else:
        require_pinned_period(request, table)


def test_a_pinned_chunk_requests_its_pinned_periods_whatever_period_the_group_found():
    window = RequestedWindow(kind="latest", recorded=RecordedRead(2017, ("2017-01",)))
    request = _request(stat_var=_STAT_VAR_A, recipient="country/TGO", window=window)
    chunk = ShapeChunk(
        member_indices=(0,),
        bare_stat_vars=(_BARE_A,),
        role_bindings={},
        index_by_stat_var={_BARE_A: 0},
    )

    assert _chunk_time_period(chunk, {0: request}, year=None, period="2017-02") == ["2017-01"]


@pytest.mark.parametrize("served", [["2017-02"], ["2017-01", "2017-02"]])
def test_a_pinned_member_is_refused_a_row_of_any_other_period(served: list[str]):
    window = RequestedWindow(kind="latest", recorded=RecordedRead(2017, ("2017-01",)))
    request = _request(stat_var=_STAT_VAR_A, recipient="country/TGO", window=window)
    table = pa.table({"TIME_PERIOD": pa.array(served, pa.string())})

    with pytest.raises(UpstreamVersionChangedError):
        require_pinned_period(request, table)


def test_a_pinned_group_never_serves_a_member_the_period_another_member_pinned():
    """Each pin has a row only at the other's period, so a newest-period read of the group would
    wrongly serve one.
    """
    live = {
        _BARE_A: dict.fromkeys(_RECIPIENTS, ("2017-02",)),
        _BARE_B: dict.fromkeys(_RECIPIENTS, ("2017-01",)),
    }
    sdmx, _reads = _held_sdmx(live)
    graph = FakeGraphReader(
        facets={(bare, r): [_facet("facet1")] for bare in live for r in _RECIPIENTS}
    )
    coverage = build_coverage_index(
        [(bare, "facet1", "country/DONOR", r, [2017]) for bare in live for r in _RECIPIENTS],
        role_names=dict.fromkeys(live, RoleNames(donor="donor", recipient="recipient")),
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    pins = {_BARE_A: "2017-01", _BARE_B: "2017-02"}

    with pytest.raises(UpstreamVersionChangedError):
        result = materialise_group(
            [
                MaterialisationRequest(
                    stat_var=f"dcid:{bare}",
                    role_bindings={"recipient": list(_RECIPIENTS)},
                    declared_roles=("recipient",),
                    facet_bindings=_BOUND_FACETS,
                    window=RequestedWindow(
                        kind="latest", recorded=RecordedRead(2017, (pins[bare],))
                    ),
                )
                for bare in live
            ],
            sdmx=sdmx,
            graph=graph,
            parties={},
            materialiser_build="build-123",
            capability_version="cap-v1",
            coverage=coverage,
            member_concurrency=1,
        )
        list(result.frame_chunks())


def test_a_pinned_group_member_the_graph_holds_no_series_of_is_refused():
    held = dict.fromkeys(_RECIPIENTS, _JAN_FEB)
    sdmx, _reads = _held_sdmx({_BARE_A: {}, _BARE_B: held})
    graph = FakeGraphReader(facets={(_BARE_B, r): [_facet("facet1")] for r in _RECIPIENTS})
    coverage = build_coverage_index(
        [(_BARE_B, "facet1", "country/DONOR", r, [2017]) for r in _RECIPIENTS],
        role_names=dict.fromkeys(
            (_BARE_A, _BARE_B), RoleNames(donor="donor", recipient="recipient")
        ),
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    window = RequestedWindow(kind="latest", recorded=RecordedRead(2017, ("2017-01",)))

    with pytest.raises(UpstreamVersionChangedError):
        result = materialise_group(
            [
                MaterialisationRequest(
                    stat_var=f"dcid:{bare}",
                    role_bindings={"recipient": list(_RECIPIENTS)},
                    declared_roles=("recipient",),
                    facet_bindings=_BOUND_FACETS,
                    window=window,
                )
                for bare in (_BARE_A, _BARE_B)
            ],
            sdmx=sdmx,
            graph=graph,
            parties={},
            materialiser_build="build-123",
            capability_version="cap-v1",
            coverage=coverage,
            member_concurrency=1,
        )
        list(result.frame_chunks())


@_PATHS
def test_latest_keeps_the_newest_period_for_a_member_that_elects_no_year(path: str):
    served, reads, year = _served_latest(
        path, indexed=_TWO_REACH_2018, live=_TWO_REACH_2018, build_year=2014
    )

    assert reads == [(_variables(path), "LATEST")] + (
        [(_variables(path), "2018")] if path == "group" else []
    )
    assert served == [(recipient, "2018") for recipient in _RECIPIENTS[:2]]
    assert year in (None, (None, 2018, False))


type _Held = dict[str, dict[str, dict[str, str]]]


def _family_sdmx(held: _Held) -> tuple[SdmxClient, list[tuple[str, str | None]]]:
    reads: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        period = params.get("c[TIME_PERIOD]")
        reads.append((params["c[variableMeasured]"], period))
        body = _CSV_HEADER
        for stat_var in params["c[variableMeasured]"].split(","):
            for recipient in params["c[recipient]"].split(","):
                values = held[stat_var].get(recipient, {})
                periods = sorted(values)
                if period == "LATEST":
                    periods = periods[-1:]
                elif period is not None:
                    periods = [p for p in periods if p in period.split(",")]
                for served in periods:
                    body += _row(
                        stat_var=stat_var, recipient=recipient, year=served, value=values[served]
                    )
        return httpx.Response(
            200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )

    return SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler)), reads


def _family_mint(
    held: _Held, *, build_year: int | None = None, member_concurrency: int = 1
) -> tuple[MaterialisationResult, list[tuple[str, str | None]]]:
    recipients = sorted({recipient for series in held.values() for recipient in series})
    coverage = build_coverage_index(
        [
            (bare, "facet1", "country/DONOR", recipient, sorted({int(p[:4]) for p in values}))
            for bare, series in held.items()
            for recipient, values in series.items()
        ],
        role_names=dict.fromkeys(held, RoleNames(donor="donor", recipient="recipient")),
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A",
                measurement_method="GrantEquivalent",
                unit="USD",
                observation_period="P1Y",
            )
        },
        build_year=build_year,
    )
    sdmx, reads = _family_sdmx(held)
    graph = FakeGraphReader(
        facets={(bare, r): [_facet("facet1")] for bare in held for r in recipients}
    )
    result = materialise_group(
        [
            MaterialisationRequest(
                stat_var=f"dcid:{bare}",
                role_bindings={"recipient": recipients},
                declared_roles=("recipient",),
                facet_bindings=_BOUND_FACETS,
                window=RequestedWindow(kind="latest"),
            )
            for bare in held
        ],
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
        member_concurrency=member_concurrency,
    )
    return result, reads


def _rows(result: MaterialisationResult) -> list[tuple[str, str, str, float]]:
    rows: list[tuple[str, str, str, float]] = []
    for frame in result.frame_chunks():
        stat_var, recipient, period, value = (
            frame.columns.index(name) for name in ("stat_var", "recipient", "time_period", "value")
        )
        rows.extend(
            (str(row[stat_var]), str(row[recipient]), str(row[period]), float(row[value]))
            for row in frame.rows
        )
    return sorted(rows)


# B alone would elect 2019. Pooled, 2017 has all six series, so the family elects it.
_A_TO_2017 = {f"country/R{i}": {"2016": "1", "2017": "10" if i == 1 else "1"} for i in range(1, 6)}
_B_TO_2019 = {"country/R1": {"2017": "20", "2018": "5", "2019": "99"}}


def test_a_latest_group_serves_the_one_year_its_family_elects():
    result, reads = _family_mint({_BARE_A: _A_TO_2017, _BARE_B: _B_TO_2019})

    rows = _rows(result)
    assert {period for _, _, period, _ in rows} == {"2017"}
    assert sum(value for _, recipient, _, value in rows if recipient == "country/R1") == 30
    assert reads == [(f"{_BARE_A},{_BARE_B}", "2017")]
    assert result.trace.applied_window == {
        "kind": "latest",
        "start_year": 2017,
        "end_year": 2017,
        "origin": "query",
    }
    assert {
        stat_var: (latest.elected, latest.served)
        for stat_var, latest in result.latest_years.items()
    } == {_STAT_VAR_A: (2017, 2017), _STAT_VAR_B: (2017, 2017)}


def test_a_group_member_with_no_row_in_the_family_year_serves_nothing():
    result, reads = _family_mint(
        {_BARE_A: _A_TO_2017, _BARE_B: {"country/R1": {"2018": "5", "2019": "99"}}}
    )

    assert {stat_var for stat_var, *_ in _rows(result)} == {_STAT_VAR_A}
    assert result.coverage.rows == 5
    assert reads == [(f"{_BARE_A},{_BARE_B}", "2017")]
    latest = result.latest_years[_STAT_VAR_B]
    assert (latest.elected, latest.served) == (2017, None)


def test_a_latest_group_the_index_elects_no_year_for_serves_the_newest_period_of_the_read():
    result, reads = _family_mint({_BARE_A: _A_TO_2017, _BARE_B: _B_TO_2019}, build_year=2014)

    assert _rows(result) == [(_STAT_VAR_B, "country/R1", "2019", 99.0)]
    assert reads == [(f"{_BARE_A},{_BARE_B}", "LATEST"), (f"{_BARE_A},{_BARE_B}", "2019")]
    assert result.trace.applied_window is not None
    assert (
        result.trace.applied_window["start_year"],
        result.trace.applied_window["end_year"],
    ) == (2019, 2019)


def test_a_latest_group_reads_once_per_chunk_whatever_its_members_end_at():
    members = {
        f"LatestWindowMember{name}": {
            f"country/R{i}": {"2016": "1", "2017": "1", **({"2018": "7"} if i == 1 else {})}
            for i in range(1, 6)
        }
        for name in "CDEFGH"
    }

    result, reads = _family_mint(members, member_concurrency=2)

    names = list(members)
    assert reads == [(",".join(names[:3]), "2017"), (",".join(names[3:]), "2017")]
    assert result.coverage.rows == 30
    assert {period for _, _, period, _ in _rows(result)} == {"2017"}


def test_a_latest_fallback_reads_the_latest_chunks_alone_under_a_budget_of_its_own():
    """Each pass reads 51 or 60 raw rows under a budget of 100, so the fallback must read only the
    `LATEST` chunks, each pass with its budget.
    """
    bare_c = "LatestWindowMemberC"
    a_held = {"country/R1": {"2016": "1", "2017": "2"}}
    reads: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        variables, period = params["c[variableMeasured]"], params.get("c[TIME_PERIOD]")
        reads.append((variables, period))
        body = _CSV_HEADER
        if variables == bare_c:
            body += "".join(
                _row(
                    stat_var=bare_c,
                    recipient="country/R1",
                    year=str(1960 + i),
                    value="3",
                    facet_id="facet1" if i < 4 else "facet2",
                )
                for i in range(60)
            )
        elif period in ("LATEST", "2017"):
            body += _row(stat_var=_BARE_A, recipient="country/R1", year="2017", value="2")
            body += "".join(
                _row(
                    stat_var=_BARE_A,
                    recipient="country/R1",
                    year="2017",
                    value="5",
                    facet_id=f"other{i}",
                )
                for i in range(50)
            )
        return httpx.Response(
            200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )

    coverage = build_coverage_index(
        [
            *((_BARE_A, "facet1", "country/DONOR", r, [2016, 2018]) for r in a_held),
            (bare_c, "facet1", "country/DONOR", "country/R1", list(range(1960, 1964))),
        ],
        role_names=dict.fromkeys(
            (_BARE_A, bare_c), RoleNames(donor="donor", recipient="recipient")
        ),
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A",
                measurement_method="GrantEquivalent",
                unit="USD",
                observation_period="P1Y",
            )
        },
    )
    recipients = sorted(a_held)
    graph = FakeGraphReader(
        facets={(bare, r): [_facet("facet1")] for bare in (_BARE_A, bare_c) for r in recipients}
    )

    result = materialise_group(
        [
            MaterialisationRequest(
                stat_var=f"dcid:{bare}",
                role_bindings={"recipient": recipients},
                declared_roles=("recipient",),
                facet_bindings=_BOUND_FACETS,
                window=window,
            )
            for bare, window in (
                (_BARE_A, RequestedWindow(kind="latest")),
                (bare_c, RequestedWindow(kind="all")),
            )
        ],
        sdmx=SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler)),
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
        ceiling=5,
    )

    assert [read for read in reads if read[0] == bare_c] == [(bare_c, None)]
    served = _rows(result)
    assert {period for stat_var, _, period, _ in served if stat_var == _STAT_VAR_A} == {"2017"}
    assert sum(1 for stat_var, *_ in served if stat_var == f"dcid:{bare_c}") == 4


def _open_group_mint(
    held: _Held,
    *,
    observation_period: str = "P1Y",
    build_year: int | None = 2014,
    on_record: Callable[[], None] | None = None,
    before_mint: Callable[[], None] | None = None,
) -> tuple[MaterialisationResult, list[tuple[str, str | None]]]:
    reads: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        period = params.get("c[TIME_PERIOD]")
        reads.append((params["c[variableMeasured]"], period))
        body = _CSV_HEADER
        for stat_var in params["c[variableMeasured]"].split(","):
            for recipient, values in held[stat_var].items():
                periods = sorted(values)
                if period == "LATEST":
                    periods = periods[-1:]
                elif period is not None:
                    periods = [p for p in periods if p in period.split(",")]
                for served in periods:
                    body += _row(
                        stat_var=stat_var, recipient=recipient, year=served, value=values[served]
                    )
        return httpx.Response(
            200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )

    coverage = build_coverage_index(
        [
            (bare, "facet1", "country/DONOR", recipient, sorted({int(p[:4]) for p in values}))
            for bare, series in held.items()
            for recipient, values in series.items()
        ],
        role_names=dict.fromkeys(held, RoleNames(donor="donor", recipient="recipient")),
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A",
                measurement_method="GrantEquivalent",
                unit="USD",
                observation_period=observation_period,
            )
        },
        build_year=build_year,
    )
    if on_record is not None:
        recording = group_generation.GroupRowStreamer._record_member

        def sampling(self, index, member):
            on_record()
            return recording(self, index, member)

        group_generation.GroupRowStreamer._record_member = sampling
    if before_mint is not None:
        before_mint()
    try:
        result = materialise_group(
            [
                MaterialisationRequest(
                    stat_var=f"dcid:{bare}",
                    role_bindings={},
                    declared_roles=("recipient",),
                    facet_bindings=_BOUND_FACETS,
                    window=RequestedWindow(kind="latest"),
                )
                for bare in held
            ],
            sdmx=SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler)),
            graph=FakeGraphReader(facets={(bare, ""): [_facet("facet1")] for bare in held}),
            parties={},
            materialiser_build="build-123",
            capability_version="cap-v1",
            coverage=coverage,
        )
    finally:
        if on_record is not None:
            group_generation.GroupRowStreamer._record_member = recording
    return result, reads


def _held_bytes_while_serving(
    older: int,
) -> tuple[int, list[tuple[str, str | None]], list[tuple[str, str, str, float]]]:
    peak = 0
    baseline = 0

    def start() -> None:
        nonlocal baseline
        baseline = pa.total_allocated_bytes()

    def sample() -> None:
        nonlocal peak
        peak = max(peak, pa.total_allocated_bytes() - baseline)

    result, reads = _open_group_mint(
        {
            _BARE_A: {f"country/A{i:05d}": {"2015": "1", "2016": "1"} for i in range(older)},
            _BARE_B: {"country/B": {"2018": "5", "2019": "9"}},
        },
        on_record=sample,
        before_mint=start,
    )
    return peak, reads, _rows(result)


def test_a_latest_fallback_holds_only_the_served_period_while_it_serves():
    """The fallback reads `LATEST` then that period alone, so four times as many older series use no
    more memory.
    """
    small, small_reads, small_rows = _held_bytes_while_serving(2_000)
    large, large_reads, large_rows = _held_bytes_while_serving(8_000)

    assert small_rows == large_rows == [(_STAT_VAR_B, "country/B", "2019", 9.0)]
    assert (
        sorted(small_reads)
        == sorted(large_reads)
        == sorted((bare, period) for bare in (_BARE_A, _BARE_B) for period in ("LATEST", "2019"))
    )
    assert large <= small + 64 * 1024, (small, large)


@pytest.mark.parametrize(
    ("observation_period", "older", "newest"),
    [
        pytest.param("P1M", ("2024-10", "2024-11"), ("2024-11", "2024-12"), id="monthly"),
        pytest.param("P1D", ("2024-12-29", "2024-12-30"), ("2024-12-30", "2024-12-31"), id="daily"),
    ],
)
def test_a_latest_group_finer_than_a_year_rereads_the_exact_period_it_found(
    observation_period: str, older: tuple[str, str], newest: tuple[str, str]
):
    """A finer-than-year facet needs the second read at the exact period, which B answers and A does
    not.
    """
    result, reads = _open_group_mint(
        {
            _BARE_A: {"country/R1": dict.fromkeys(older, "1")},
            _BARE_B: {"country/R1": {newest[0]: "5", newest[1]: "9"}},
        },
        observation_period=observation_period,
    )

    assert _rows(result) == [(_STAT_VAR_B, "country/R1", newest[1], 9.0)]
    assert sorted(reads) == sorted(
        (bare, period) for bare in (_BARE_A, _BARE_B) for period in ("LATEST", newest[1])
    )


# Rebuilding a recorded group: every member, served or not, reads its recorded periods.

_UN_A = "undata/RecordedMemberA"
_UN_B = "undata/RecordedMemberB"
_UN_FACET = "un-facet"
_PLACES = ("country/KEN", "country/GHA")


class _UnReader:
    def __init__(self, held: dict[str, dict[str, tuple[str, ...]]]) -> None:
        self.held = held

    def observation_facets_batch(
        self,
        stat_vars: list[str],
        entities: list[str],
        needs_dates: bool = False,
        *,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        return {
            variable: {
                place: [_un_facet(periods)]
                for place in entities
                if (periods := self.held.get(variable, {}).get(place))
            }
            for variable in stat_vars
        }


def _un_facet(periods: tuple[str, ...] = ("2017",)) -> Facet:
    return Facet(
        facet_id=_UN_FACET,
        provenance_id="undata/p/WHO",
        unit="USD",
        obs_count=len(periods),
        earliest_date=min(periods),
        latest_date=max(periods),
        dates=periods,
        values=tuple(1.0 for _ in periods),
    )


class _UnGraph(FakeGraphReader):
    def __init__(self, held: dict[str, dict[str, tuple[str, ...]]]) -> None:
        super().__init__(
            facets={(bare, place): [_un_facet()] for bare in held for place in _PLACES}
        )
        self._reader = _UnReader(held)

    def un_observation_reader(self) -> _UnReader:  # ty: ignore[invalid-method-override]
        return self._reader


_RECORDED_A = RecordedRead(2017, ("2017-01",))
_UNSERVED_B = RecordedRead(2017, ("2017-01",), served=False)

_CHANGES = {
    "none": ({"2017-01"}, set()),
    "b_at_the_recorded_period": ({"2017-01"}, {"2017-01"}),
    "b_at_a_later_period": ({"2017-01"}, {"2017-02"}),
    "a_at_a_later_period": ({"2017-01", "2017-02"}, set()),
    "recorded_period_removed": ({"2017-02"}, set()),
}
_REFUSED = {"b_at_the_recorded_period": "B", "recorded_period_removed": "A"}


def _rebuild_group(
    source: str,
    change: str,
    windows: tuple[RequestedWindow, RequestedWindow],
    filters: list[str | None],
    monkeypatch: pytest.MonkeyPatch,
) -> MaterialisationResult:
    """Rebuilds A and B from `sdmx` or `un` with `_CHANGES[change]` applied, appending each read's
    period filter to `filters`.
    """
    un_read = observation_rows.un_observation_batches

    def recorded_un_read(*args, **kwargs):
        periods, latest = kwargs["periods"], kwargs["latest"]
        filters.append(",".join(sorted(periods)) if periods else "LATEST" if latest else None)
        return un_read(*args, **kwargs)

    monkeypatch.setattr(observation_rows, "un_observation_batches", recorded_un_read)
    added_a, added_b = _CHANGES[change]
    periods = {
        "a": tuple(sorted({"2016-12", *added_a})),
        "b": tuple(sorted({"2016-12", *added_b})),
    }
    if source == "un":
        bares = {"a": _UN_A, "b": _UN_B}
        held = {bares[k]: dict.fromkeys(_PLACES, periods[k]) for k in bares}
        graph: FakeGraphReader = _UnGraph(held)
        sdmx, reads = _held_sdmx({})
        roles: tuple[str, ...] = ("observationAbout",)
        coverage = None
    else:
        bares = {"a": _BARE_A, "b": _BARE_B}
        held = {bares[k]: dict.fromkeys(_PLACES, periods[k]) for k in bares}
        graph = FakeGraphReader(
            facets={(bare, place): [_facet("facet1")] for bare in held for place in _PLACES}
        )
        sdmx, reads = _held_sdmx(held)
        roles = ("recipient",)
        coverage = build_coverage_index(
            [(bare, "facet1", "country/DONOR", p, [2016, 2017]) for bare in held for p in _PLACES],
            role_names=dict.fromkeys(held, RoleNames(donor="donor", recipient="recipient")),
            facet_metadata={
                "facet1": FacetMetadata(
                    provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
                )
            },
        )
    try:
        result = materialise_group(
            [
                MaterialisationRequest(
                    stat_var=f"dcid:{bares[key]}",
                    role_bindings={roles[0]: list(_PLACES)},
                    declared_roles=roles,
                    facet_bindings=_BOUND_FACETS if source == "sdmx" else {},
                    window=window,
                )
                for key, window in zip("ab", windows, strict=True)
            ],
            sdmx=sdmx,
            graph=graph,
            parties={},
            materialiser_build="build-123",
            capability_version="cap-v1",
            coverage=coverage,
            member_concurrency=1,
        )
        list(result.frame_chunks())
    finally:
        filters.extend(period for _variables, period in reads)
    return result


@pytest.mark.parametrize("change", list(_CHANGES))
@pytest.mark.parametrize("source", ["sdmx", "un"])
def test_rebuild_period_matrix(source: str, change: str, monkeypatch: pytest.MonkeyPatch):
    """Both members read January alone. A B row there, or A losing January, refuses with
    `version_replaced`; February is never read.
    """
    windows = (
        RequestedWindow(kind="latest", recorded=_RECORDED_A),
        RequestedWindow(kind="latest", recorded=_UNSERVED_B),
    )
    bares = {"A": _UN_A, "B": _UN_B} if source == "un" else {"A": _BARE_A, "B": _BARE_B}
    filters: list[str | None] = []

    if change in _REFUSED:
        with pytest.raises(PinnedPeriodGoneError, match=f"dcid:{bares[_REFUSED[change]]} "):
            _rebuild_group(source, change, windows, filters, monkeypatch)
        assert filters and set(filters) == {"2017-01"}
        return
    result = _rebuild_group(source, change, windows, filters, monkeypatch)

    assert filters and set(filters) == {"2017-01"}
    served = result.latest_years
    assert {name: (y.served, y.served_period) for name, y in served.items()} == {
        f"dcid:{bares['A']}": (2017, "2017-01"),
        f"dcid:{bares['B']}": (None, None),
    }


@pytest.mark.parametrize("source", ["sdmx", "un"])
def test_a_year_read_with_no_recorded_window_serves_the_newest_period(
    source: str, monkeypatch: pytest.MonkeyPatch
):
    windows = (RequestedWindow(kind="latest"), RequestedWindow(kind="latest"))
    filters: list[str | None] = []

    result = _rebuild_group(source, "a_at_a_later_period", windows, filters, monkeypatch)

    assert filters == (["LATEST", None] if source == "un" else ["2017", "LATEST", "2017-02"])
    assert result.coverage.rows == 2
    assert [(y.served, y.served_period) for y in result.latest_years.values()] == [
        (2017, "2017-02"),
        (None, None),
    ]
