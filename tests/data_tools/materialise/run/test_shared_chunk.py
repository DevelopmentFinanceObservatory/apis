"""One shared SDMX chunk for several group members: its survivor ceiling and a fetch the
mixer rejects."""

from __future__ import annotations

import json
import weakref
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import httpx
import pyarrow as pa
import pytest

from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.datacommons.sdmx.errors import SdmxIncompatibleVariablesError, SdmxResponseError
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.facets.candidates import CoverageAdmission, FacetBinding
from dfo_data_tools.materialise.facets.selection import FacetSelection
from dfo_data_tools.materialise.run import generation as generation_module
from dfo_data_tools.materialise.run import group_generation, served_rows
from dfo_data_tools.materialise.run import served_rows as served_rows_module
from dfo_data_tools.materialise.run.pipeline import materialise_group
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.errors import MembersNotHeldError, OverCeilingError
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.materialise._table_support import table_from_cells
from tests.data_tools.materialise.conftest import FakeGraphReader

_BOUND_FACETS = {
    "provenance": FacetBinding(state="bound", ref="OECD_DAC2A"),
    "measurementMethod": FacetBinding(state="bound", ref="GrantEquivalent"),
    "unit": FacetBinding(state="bound", ref="USD"),
}


def _facet(facet_id: str) -> Facet:
    return Facet(
        facet_id=facet_id,
        provenance_id="OECD_DAC2A",
        measurement_method="GrantEquivalent",
        unit="USD",
        obs_count=1,
        earliest_date="2015",
        latest_date="2015",
    )


def _coverage_for(entries: list[tuple[str, str, str]]) -> CoverageIndex:
    """Build coverage for each StatVar/recipient/facet triple with metadata
    matching `_facet` and `_BOUND_FACETS`.
    """
    bare_stat_vars = {bare for bare, _, _ in entries}
    role_names = {bare: RoleNames(donor="donor", recipient="recipient") for bare in bare_stat_vars}
    facet_ids = {facet_id for _, _, facet_id in entries}
    facet_metadata = {
        facet_id: FacetMetadata(
            provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
        )
        for facet_id in facet_ids
    }
    rows = [
        (bare, facet_id, "country/DONOR", recipient, [2015])
        for bare, recipient, facet_id in entries
    ]
    return build_coverage_index(rows, role_names=role_names, facet_metadata=facet_metadata)


def _request_for(*, stat_var: str, recipient: str) -> MaterialisationRequest:
    """One member bound to `recipient`. Two members with the same `recipient` share one chunk
    (`_plan_collection_chunks`) and stay distinguishable by `stat_var`."""
    return MaterialisationRequest(
        stat_var=stat_var,
        role_bindings={"recipient": [recipient]},
        declared_roles=("recipient",),
        facet_bindings=_BOUND_FACETS,
        window=RequestedWindow(kind="all"),
    )


def _sdmx_client_for(bodies_by_entity: dict[str, str]) -> tuple[SdmxClient, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        query = str(request.url.params.get("c[recipient]"))
        return httpx.Response(
            200,
            text=bodies_by_entity[query],
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    return SdmxClient(
        base_url="https://datacommons.one.org/core/api", transport=httpx.MockTransport(handler)
    ), requests


@pytest.mark.parametrize("second_facet", ["facet1", "facet2"], ids=["alike", "own-facet"])
def test_generate_chunk_survivor_ceiling_overshoot_bounded_to_one_batch(second_facet: str):
    """With ceiling 30, the 500 surviving rows are checked in 20-row batches,
    bounding overshoot at 20. Two members share the chunk, so the error
    includes its multi-member clause, whether or not they dispatch the same facet.
    """
    stat_var_0 = "dcid:ChunkOvershootBoundMemberA"
    stat_var_1 = "dcid:ChunkOvershootBoundMemberB"
    bare_0 = stat_var_0.removeprefix("dcid:")
    bare_1 = stat_var_1.removeprefix("dcid:")
    recipient = "country/KEN"
    ceiling = 30
    batch_size = 20

    def _cell(*, stat_var: str, year: str, facet_id: str) -> dict[str, str | None]:
        return {
            "variableMeasured": stat_var,
            "recipient": recipient,
            "unit": "USD",
            "measurementMethod": "GrantEquivalent",
            "observationPeriod": None,
            "provenance": "OECD_DAC2A",
            "TIME_PERIOD": year,
            "OBS_VALUE": "1000",
            "scalingFactor": None,
            "facetId": facet_id,
        }

    cells = [_cell(stat_var=bare_0, year="2010", facet_id="facet1")]
    cells += [_cell(stat_var=bare_1, year=str(2000 + i), facet_id=second_facet) for i in range(500)]
    table = table_from_cells(cells, roles=("recipient",))

    consumed: list[int] = []

    def _batches() -> Iterator[pa.RecordBatch]:
        for batch in table.to_batches(max_chunksize=batch_size):
            consumed.append(batch.num_rows)
            yield batch

    @contextmanager
    def fake_stream_data_batches(
        **kwargs: object,
    ) -> Iterator[tuple[tuple[str, ...], Iterator[pa.RecordBatch]]]:
        yield ("recipient",), _batches()

    sdmx, _requests = _sdmx_client_for({})
    sdmx.stream_data_batches = fake_stream_data_batches  # type: ignore[method-assign]

    selections = {
        axis: FacetSelection(
            axis=axis,
            ref=ref,
            basis="bound",
            default_policy=None,
            default_policy_version=None,
            selection_reason=None,
            dispatch_facet_id="facet1",
        )
        for axis, ref in (
            ("provenance", "OECD_DAC2A"),
            ("measurementMethod", "GrantEquivalent"),
            ("unit", "USD"),
        )
    }
    requests = [
        ("0", _request_for(stat_var=stat_var_0, recipient=recipient)),
        ("1", _request_for(stat_var=stat_var_1, recipient=recipient)),
    ]
    plans = [
        generation_module.MemberFetchPlan(
            selections=selections,
            dispatch_ids=("facet1",),
            admission=CoverageAdmission(),
            conversion_plan=None,
        ),
        generation_module.MemberFetchPlan(
            selections=selections,
            dispatch_ids=(second_facet,),
            admission=CoverageAdmission(),
            conversion_plan=None,
        ),
    ]
    chunk = generation_module.ShapeChunk(
        member_indices=(0, 1),
        bare_stat_vars=(bare_0, bare_1),
        role_bindings=requests[0][1].role_bindings,
        index_by_stat_var={bare_0: 0, bare_1: 1},
    )

    with pytest.raises(OverCeilingError) as excinfo:
        generation_module.generate_chunk(
            chunk,
            requests,
            plans,
            sdmx=sdmx,
            graph=FakeGraphReader(),
            ceiling=ceiling,
            raw_budget=served_rows.RawRowBudget(ceiling),
        )

    message = str(excinfo.value)
    assert stat_var_1 in message
    assert stat_var_0 not in message
    assert (
        "fetched together with 1 other member(s) sharing this member's own "
        "entity scope, in one combined SDMX request"
    ) in message

    member_1_survivors_at_abort = sum(consumed) - 1  # member 0's own single row
    assert member_1_survivors_at_abort > ceiling
    assert member_1_survivors_at_abort <= ceiling + batch_size


_REJECTED_CHUNK_STAT_VARS = ("SharedChunkAbsentMember", "SharedChunkHeldMember")


_REJECTED_CHUNK_RECIPIENT = "country/KEN"


def _rejected_chunk_graph(*, held: tuple[str, ...]) -> FakeGraphReader:
    """Facets for both shared-chunk members; a graph node only for `held`."""
    return FakeGraphReader(
        facets={
            (bare, _REJECTED_CHUNK_RECIPIENT): [_facet("facet1")]
            for bare in _REJECTED_CHUNK_STAT_VARS
        },
        arcs={bare: {"typeOf": ("StatisticalVariable",)} for bare in held},
    )


def _materialise_rejected_chunk(graph: FakeGraphReader) -> None:
    """Materialises two members in one chunk (one lane) whose SDMX fetch the
    mixer rejects for incompatible observation properties."""
    rejection = json.dumps(
        {
            "message": "resolveSdmxEntityShape: incompatible observationProperties for "
            'stat var "SharedChunkAbsentMember": got [observationAbout], want [recipient]',
            "code": 3,
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text=rejection, headers={"content-type": "application/json"})

    materialise_group(
        [
            _request_for(stat_var=f"dcid:{bare}", recipient=_REJECTED_CHUNK_RECIPIENT)
            for bare in _REJECTED_CHUNK_STAT_VARS
        ],
        sdmx=SdmxClient(
            base_url="https://datacommons.one.org/core/api",
            transport=httpx.MockTransport(handler),
        ),
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        member_concurrency=1,
        coverage=_coverage_for(
            [(bare, _REJECTED_CHUNK_RECIPIENT, "facet1") for bare in _REJECTED_CHUNK_STAT_VARS]
        ),
    )


def test_rejected_chunk_names_the_stat_var_with_no_graph_node():
    graph = _rejected_chunk_graph(held=("SharedChunkHeldMember",))

    with pytest.raises(MembersNotHeldError) as excinfo:
        _materialise_rejected_chunk(graph)

    assert excinfo.value.stat_vars == ("SharedChunkAbsentMember",)
    assert isinstance(excinfo.value.__cause__, SdmxIncompatibleVariablesError)
    assert graph.node_arcs_many_calls[-1] == (_REJECTED_CHUNK_STAT_VARS, ("typeOf",))
    # A budgeted probe maps unprobed StatVars to `None`, the same as absent ones.
    assert graph.last_individual_probe_budget is None


def test_rejected_chunk_with_every_stat_var_held_keeps_the_sdmx_error():
    graph = _rejected_chunk_graph(held=_REJECTED_CHUNK_STAT_VARS)

    with pytest.raises(SdmxIncompatibleVariablesError):
        _materialise_rejected_chunk(graph)


class _TypeOfProbeFailsGraphReader(FakeGraphReader):
    """Fails the `typeOf` probe the way a graph outage would."""

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        if tuple(properties) == ("typeOf",):
            raise GraphReadError("graph unavailable")
        return super().node_arcs_many(
            dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )


def test_rejected_chunk_whose_probe_fails_keeps_the_sdmx_error():
    graph = _TypeOfProbeFailsGraphReader(
        facets={
            (bare, _REJECTED_CHUNK_RECIPIENT): [_facet("facet1")]
            for bare in _REJECTED_CHUNK_STAT_VARS
        },
    )

    with pytest.raises(SdmxIncompatibleVariablesError):
        _materialise_rejected_chunk(graph)


def _member_cells(stat_var: str, facet_id: str | None, year: str, value: str, method: str):
    return {
        "variableMeasured": stat_var,
        "recipient": "country/KEN",
        "unit": "USD",
        "measurementMethod": method,
        "provenance": "OECD_DAC2A",
        "TIME_PERIOD": year,
        "OBS_VALUE": value,
        "facetId": facet_id,
    }


def _routing_plan(
    dispatch_ids: tuple[str, ...], admission=None, *, method: str = "GrantEquivalent"
):
    selections = {
        "measurementMethod": FacetSelection(
            axis="measurementMethod",
            ref=method,
            basis="bound",
            default_policy=None,
            default_policy_version=None,
            selection_reason=None,
            dispatch_facet_id="f0",
        )
    }
    # A group's members share its selections, and each holds its own dispatch and admission.
    return generation_module.MemberFetchPlan(
        selections=selections,
        dispatch_ids=dispatch_ids,
        admission=admission or CoverageAdmission(),
        conversion_plan=None,
    )


_ROUTING_BARE = ("RoutedA", "RoutedB", "RoutedC", "RoutedUnserved")
# Each member's rows mix its own facet, another member's, none, an unparsed value, a year out
# of the window and a method the selection does not serve.
_ROUTING_CELLS = [
    _member_cells(bare, facet, year, value, method)
    for position, bare in enumerate(_ROUTING_BARE)
    for facet in (f"f{position}", f"f{(position + 1) % 4}", None)
    for year, value, method in (
        ("2012", "1.5", "GrantEquivalent"),
        ("2013", "x", "GrantEquivalent"),
        ("2019", "2", "GrantEquivalent"),
        ("2014", "3", "Disbursement"),
    )
]


def _outcome(rows_of, schema: pa.Schema):
    """Each member's served and share rows, in the order the members come, or the refusal."""
    try:
        return [
            (
                index,
                *(
                    pa.Table.from_batches(rows, schema=schema).to_pylist()
                    for rows in (passed.served, passed.share)
                ),
            )
            for index, passed in rows_of()
        ]
    except SdmxResponseError as error:
        return error.args


def _one_at_a_time(batch: pa.RecordBatch, members, *, index_by, plans, requests, latest, schema):
    """The `_outcome` of masking each of `members` alone."""
    routed = generation_module.columnar.split_by_variable(batch, index_by_bare_stat_var=index_by)
    return _outcome(
        lambda: [
            (
                index,
                generation_module.member_survivors(
                    routed[index],
                    plan=plans[index],
                    request=requests[index],
                    latest=index in latest,
                    schema=schema,
                ),
            )
            for index in members
        ],
        schema,
    )


def _together(batch: pa.RecordBatch, *, index_by, plans, requests, latest, schema):
    """The `_outcome` of `batch_survivors`, its members grouped as a chunk groups them."""
    alike = generation_module.members_alike(
        index_by.values(), plans=plans, requests=requests, latest=latest
    )
    return _outcome(
        lambda: generation_module.batch_survivors(
            batch,
            alike=alike,
            index_by_bare_stat_var=index_by,
            plans=plans,
            requests=requests,
            latest=latest,
            schema=schema,
        ),
        schema,
    )


def _routing_request(bare: str, window: RequestedWindow) -> MaterialisationRequest:
    return MaterialisationRequest(
        stat_var=f"dcid:{bare}",
        role_bindings={"recipient": ["country/KEN"]},
        declared_roles=("recipient",),
        facet_bindings=_BOUND_FACETS,
        window=window,
    )


@pytest.mark.parametrize(
    "third_admission",
    [
        pytest.param(CoverageAdmission(), id="masks-pass"),
        # The member's rows naming no facet refuse its scoped admission.
        pytest.param(
            CoverageAdmission(
                pairs_by_facet={"f2": frozenset()},
                role_names=RoleNames(donor=None, recipient="recipient"),
            ),
            id="refused",
        ),
    ],
)
def test_a_batch_is_masked_once_for_what_its_members_share(monkeypatch, third_admission):
    """The observed, selection and window masks run once a batch, not once a member, and each
    member keeps the rows, or meets the refusal, that masking it alone gives."""
    table = table_from_cells(_ROUTING_CELLS, roles=("recipient",))
    batch = table.combine_chunks().to_batches()[0]
    plans = [
        _routing_plan(("f0",)),
        _routing_plan(("f1", "f2")),
        _routing_plan(("f2",), third_admission),
        _routing_plan(()),
    ]
    window = RequestedWindow(kind="range", start_year=2010, end_year=2015)
    requests = {index: _routing_request(bare, window) for index, bare in enumerate(_ROUTING_BARE)}
    index_by = {bare: index for index, bare in enumerate(_ROUTING_BARE)}
    arguments = {"plans": plans, "requests": requests, "latest": (), "schema": table.schema}

    one_at_a_time = _one_at_a_time(batch, (0, 1, 2), index_by=index_by, **arguments)
    calls: list[str] = []
    for name in ("observed_mask", "selection_mask", "range_window_mask"):
        real = getattr(generation_module.columnar, name)
        monkeypatch.setattr(
            generation_module.columnar,
            name,
            lambda *args, _real=real, _name=name, **kwargs: (
                calls.append(_name) or _real(*args, **kwargs)
            ),
        )

    batched = _together(batch, index_by=index_by, **arguments)

    assert batched == one_at_a_time
    if third_admission.pairs_by_facet is None:
        assert sorted(calls) == ["observed_mask", "range_window_mask", "selection_mask"]
        assert [len(rows) for _index, rows, _share in batched] == [2, 3, 2]
    else:
        assert "facetId" in batched[0]


_IN_WINDOW = RequestedWindow(kind="range", start_year=2010, end_year=2015)
_ALL_ROUTED = ("f0", "f1", "f2", "f3")
_SCOPED = CoverageAdmission(
    pairs_by_facet={"f1": frozenset({("", "country/KEN")})},
    role_names=RoleNames(donor=None, recipient="recipient"),
)
# The members' rows interleaved, each with a value of its own.
_INTERLEAVED = [
    _ROUTING_CELLS[offset + start] | {"OBS_VALUE": f"{repeat}{start}{offset}"}
    for repeat in range(1, 21)
    for offset in range(12)
    for start in (36, 12, 0, 24)
]
_NAMED = [cell for cell in _INTERLEAVED if cell["facetId"] is not None]


@pytest.mark.parametrize(
    ("cells", "differs", "latest", "filters"),
    [
        pytest.param(_INTERLEAVED, {}, False, 1, id="alike"),
        pytest.param(_INTERLEAVED, {}, True, 1, id="alike-latest"),
        pytest.param([], {}, False, 1, id="no-row"),
        pytest.param(_INTERLEAVED, {"dispatch_ids": ("f1",)}, False, 2, id="own-dispatch-ids"),
        pytest.param(
            _INTERLEAVED,
            {"window": RequestedWindow(kind="range", start_year=2019, end_year=2019)},
            False,
            2,
            id="own-window",
        ),
        pytest.param(_INTERLEAVED, {"method": "Disbursement"}, False, 2, id="own-selections"),
        pytest.param(_NAMED, {"admission": _SCOPED}, False, 2, id="own-admission"),
        # Rows naming no facet refuse the scoped admission, so each member is masked alone.
        pytest.param(_INTERLEAVED, {"admission": _SCOPED}, False, None, id="malformed"),
    ],
)
def test_members_alike_are_filtered_together_and_keep_their_own_rows(
    monkeypatch, cells, differs, latest, filters
):
    """Members alike in dispatch ids, admission, selections and window filter the batch once
    between them, and the second member, where it `differs`, filters it alone. Either way each
    member has the served rows, and the rows of 2019 counted for a share, that masking it alone
    gives, in the batch's order, members in order."""
    monkeypatch.setattr(
        served_rows_module,
        "_share_mask",
        lambda table: generation_module.columnar.year_mask(table, year=2019),
    )
    table = table_from_cells(cells, roles=("recipient",))
    batch = (
        table.combine_chunks().to_batches()[0]
        if cells
        else pa.RecordBatch.from_pylist([], schema=table.schema)
    )
    plans = [_routing_plan(_ALL_ROUTED) for _bare in _ROUTING_BARE]
    plans[1] = _routing_plan(
        differs.get("dispatch_ids", _ALL_ROUTED),
        differs.get("admission"),
        method=differs.get("method", "GrantEquivalent"),
    )
    windows = [_IN_WINDOW, differs.get("window", _IN_WINDOW), _IN_WINDOW, _IN_WINDOW]
    index_by = {bare: index for index, bare in enumerate(_ROUTING_BARE)}
    arguments = {
        "plans": plans,
        "requests": {
            index: _routing_request(bare, windows[index])
            for index, bare in enumerate(_ROUTING_BARE)
        },
        "latest": tuple(index_by.values()) if latest else (),
        "schema": table.schema,
    }
    alone = _one_at_a_time(batch, (0, 1, 2, 3), index_by=index_by, **arguments)
    calls: list[tuple[str, ...]] = []
    dispatched_mask = generation_module.columnar.dispatched_mask
    monkeypatch.setattr(
        generation_module.columnar,
        "dispatched_mask",
        lambda batch, *, facet_ids, admission: (
            calls.append(facet_ids)
            or dispatched_mask(batch, facet_ids=facet_ids, admission=admission)
        ),
    )

    batched = _together(batch, index_by=index_by, **arguments)

    assert batched == alone
    if filters is None:
        assert "facetId" in batched[0]
    else:
        assert len(calls) == filters
        assert [index for index, _served, _share in batched] == [0, 1, 2, 3]
        assert all(served for _index, served, _share in batched) == bool(cells)
        # A `latest` read counts no share, and a window or method of its own can leave none.
        assert any(share for _index, _served, share in batched) == (bool(cells) and not latest)


@pytest.mark.parametrize("owners", [[0] * 900 + [1] * 100, [0, 1] * 500], ids=["sorted", "mixed"])
def test_a_member_holds_the_memory_of_its_own_rows_alone(owners: list[int]):
    """A member's rows outlive the batch until the member is built, so they keep no other's."""
    rows = pa.record_batch({"value": pa.array(range(len(owners)), pa.float64())})
    split = generation_module._rows_by_member(rows, pa.array(owners, pa.int64()), members=[0, 1])
    for member, own in split.items():
        assert own.num_rows == owners.count(member)
        # Arrow pads a buffer to 64 bytes and can add a bitmap of the nulls, a bit a row.
        assert own.get_total_buffer_size() <= own.num_rows * 9 + 128


def test_a_chunk_frees_the_raw_rows_of_each_member_it_has_built(monkeypatch):
    names = ("FreedMemberA", "FreedMemberB", "FreedMemberC")
    cells = [_member_cells(name, "facet1", "2015", "1", "GrantEquivalent") for name in names]
    table = table_from_cells(cells, roles=("recipient",))

    @contextmanager
    def one_reply(**_kwargs: object):
        yield ("recipient",), iter(table.to_batches())

    sdmx, _requests = _sdmx_client_for({})
    monkeypatch.setattr(sdmx, "stream_data_batches", one_reply)
    fetched: list[weakref.ref] = []
    held: list[int] = []
    generate, serve = group_generation.generate_chunk, group_generation.servable_rows

    def generated(*args, **kwargs):
        results = generate(*args, **kwargs)
        fetched.extend(weakref.ref(result) for result in results.values())
        return results

    def served(*args, **kwargs):
        held.append(sum(result() is not None for result in fetched))
        return serve(*args, **kwargs)

    monkeypatch.setattr(group_generation, "generate_chunk", generated)
    monkeypatch.setattr(group_generation, "servable_rows", served)
    materialise_group(
        [_request_for(stat_var=f"dcid:{name}", recipient="country/KEN") for name in names],
        sdmx=sdmx,
        graph=FakeGraphReader(),
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        member_concurrency=1,
        coverage=_coverage_for([(name, "country/KEN", "facet1") for name in names]),
    )
    assert held == [3, 2, 1]


def test_a_batch_error_that_is_no_refusal_is_raised_unmasked(monkeypatch):
    """Only a refusal sends a batch to member-by-member masking. Any other error of the
    batch-wide masks is raised as it is."""
    table = table_from_cells(_ROUTING_CELLS, roles=("recipient",))
    batch = table.combine_chunks().to_batches()[0]

    def broken(*_args, **_kwargs):
        raise ValueError("batch-wide masks broke")

    def unexpected(*_args, **_kwargs):
        raise AssertionError("masked member by member")

    monkeypatch.setattr(generation_module, "survivors_by_member", broken)
    monkeypatch.setattr(generation_module, "member_survivors", unexpected)

    with pytest.raises(ValueError, match="batch-wide masks broke"):
        list(
            generation_module.batch_survivors(
                batch,
                alike=[],
                index_by_bare_stat_var={bare: index for index, bare in enumerate(_ROUTING_BARE)},
                plans=[_routing_plan((f"f{index}",)) for index in range(4)],
                requests={},
                latest=(),
                schema=table.schema,
            )
        )
