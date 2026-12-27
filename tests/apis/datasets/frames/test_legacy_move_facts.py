"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import httpx
import pytest

from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.frames import move_facts
from dfo_apis.datasets.render import render_and_store as render_render_and_store
from dfo_apis.datasets.render.render_and_store import RenderedDefinition, render_and_store
from dfo_apis.datasets.serving.reads import frame_rendering as current
from dfo_apis.datasets.serving.reads import stored_reads
from dfo_apis.datasets.versions.storage.version_lister import LiveVersionLister
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.materialise.reads.graph import GraphReader
from tests.apis.datasets import _groupby_doubles as groupby_collapse_fixtures
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._groupby_index_doubles import _hierarchical_code_index
from tests.apis.datasets._rendering_store_doubles import _FakeHeadStore
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.computed import test_exports
from tests.apis.datasets.doors.computed.test_exports import _DATASETS, _Dataset, _Rig
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.apis.datasets.frames.test_move_facts import (
    _FRAME,
)
from tests.apis.datasets.serving.reads import test_serve_groupby_collapse as groupby_collapse
from tests.apis.datasets.test_analysis_summed_roots import _aggregate
from tests.apis.datasets.test_legacy_analysis_summed_roots import _rig
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index


def test_a_re_served_frame_file_states_the_move_facts_its_link_stores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = _Rig("fetched", monkeypatch, dataset="flow")
    minted = _DATASETS["flow"].mint(rig.client, _FRAME)
    assert minted["move_facts"]["roles"][0]["column"] == "financingProvider"

    def refuse(**_kwargs: Any) -> None:
        raise AssertionError("a linked file is served without a render")

    monkeypatch.setattr(current, "render_and_store", refuse)
    monkeypatch.setattr(render_render_and_store, "render_and_store", refuse)
    served = _DATASETS["flow"].mint(rig.client, _FRAME)

    assert served["move_facts"] == minted["move_facts"]


def test_a_link_whose_facts_were_deferred_is_served_without_a_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A render left too little time skips the facts and its link stores no read of them. A
    serve of the linked file states what the link holds and renders nothing, however often."""
    rig = _Rig("fetched", monkeypatch, dataset="flow")
    with monkeypatch.context() as short:
        short.setattr(
            render_render_and_store, "move_facts_deadline", lambda _deadline, *, subject_id: None
        )
        skipped = _DATASETS["flow"].mint(rig.client, _FRAME)
    assert "move_facts" not in skipped
    renders: list[object] = []

    def recorded(**kwargs: Any) -> RenderedDefinition:
        renders.append(kwargs["options"])
        return render_and_store(**kwargs)

    monkeypatch.setattr(current, "render_and_store", recorded)
    served = [_DATASETS["flow"].mint(rig.client, _FRAME) for _ in range(2)]

    assert renders == []
    assert ["move_facts" in manifest for manifest in served] == [False, False]
    assert [manifest["artifacts"] for manifest in served] == [skipped["artifacts"]] * 2


def test_a_link_storing_that_its_file_states_no_facts_is_served_without_a_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file that states no facts, as one whose read's roles the enrichment would add, states
    none for good under its index, so a later serve renders nothing to read them again."""
    rig = _Rig("fetched", monkeypatch, dataset="flow")
    with monkeypatch.context() as stating_none:
        stating_none.setattr(move_facts.MoveFactsTap, "_facts", lambda self, deadline: None)
        minted = _DATASETS["flow"].mint(rig.client, _FRAME)
    assert "move_facts" not in minted
    renders: list[object] = []

    def recorded(**kwargs: Any) -> RenderedDefinition:
        renders.append(kwargs["options"])
        return render_and_store(**kwargs)

    # A failed refill serves the linked file, so the renders are counted, not refused.
    monkeypatch.setattr(current, "render_and_store", recorded)
    served = _DATASETS["flow"].mint(rig.client, _FRAME)

    assert "move_facts" not in served
    assert renders == []


def _route_code(client: Any, tree: dict[str, Any]) -> str | None:
    response = client.post("/api/datasets/analysis", json={"tree": tree})
    if response.status_code == 200:
        return None
    assert response.status_code == 422, response.text
    return response.json()["code"]


type _DoorRow = tuple[str, str, int, float, str]


_A_MEMBER, _B_MEMBER = groupby_collapse_fixtures._MEMBER_A, groupby_collapse_fixtures._MEMBER_B


def _door_rig(rows: Sequence[_DoorRow]) -> Any:
    """A client over the DAC2a family of `_rig` whose source serves `rows` for
    its one recipient, each facet's method that of its rows."""
    body = groupby_collapse_fixtures._CSV_HEADER + "".join(
        f"dataflow,DC:DF_OBS(1.0.0),I,{member},{groupby_collapse_fixtures._RECIPIENT},USD,{method},"
        f"NotApplicable,OECD_DAC2A,{year},{value},,{facet}\r\n"
        for member, method, year, value, facet in rows
    )
    years: dict[tuple[str, str], list[int]] = {}
    methods: dict[str, str] = {}
    for member, method, year, _value, facet in rows:
        years.setdefault((member, facet), []).append(year)
        methods[facet] = method
    coverage = FakeCoverageService(
        build_coverage_index(
            [
                (member, facet, ABSENT_ENTITY, groupby_collapse_fixtures._RECIPIENT, sorted(held))
                for (member, facet), held in years.items()
            ],
            role_names={
                member: RoleNames(donor=None, recipient="recipient") for member, _ in years
            },
            facet_metadata={
                facet: FacetMetadata(
                    provenance_id="OECD_DAC2A", measurement_method=method, unit="USD"
                )
                for facet, method in methods.items()
            },
        )
    )
    store = FakeVersionRecordDatasetStore()
    return _client(
        graph=groupby_collapse_fixtures._graph(),
        sdmx_transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                text=body,
                headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
            )
        ),
        version_store=store,
        head_writer=_FakeHeadStore(),
        code_index=_hierarchical_code_index(),
        coverage=coverage,
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )


_GRANT = groupby_collapse_fixtures._MEASUREMENT_METHOD


_MISSING_MEMBER: tuple[_DoorRow, ...] = (
    (_A_MEMBER, _GRANT, 2020, 1000.0, "facet1"),
    (_A_MEMBER, _GRANT, 2021, 1100.0, "facet1"),
    (_B_MEMBER, _GRANT, 2020, 500.0, "facet1"),
)


def _door_mint(rows: Sequence[_DoorRow] | None) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """The client, the facts the mint door states for the family's frame file with the
    default enrichment, and the root naming its version. `rows` replaces the source's rows."""
    client = _rig()[0] if rows is None else _door_rig(rows)
    spec_id, sidecar = groupby_collapse_fixtures._spec_id_and_sidecar()
    minted = groupby_collapse._mint(
        client, spec_id=spec_id, sidecar=sidecar, options={**_FRAME, "enrichment": "default"}
    )
    return (
        client,
        minted["move_facts"],
        {"spec_id": spec_id, "content_version": minted["content_version"]},
    )


def test_a_summed_read_missing_a_member_states_its_refusal_and_the_file_s_own_facts() -> None:
    """A member missing from one cell of a dataset that does not read absence as zero makes
    the summed read refuse `missing_members` as it folds. The facts state that refusal and
    describe the file's own frame of two StatVars, which a root then reads."""
    _client, facts, _root = _door_mint(_MISSING_MEMBER)

    assert facts["summed_read"] == {"refusal": "missing_members", "stat_vars": 2}
    assert (facts["rows"], facts["stat_vars"]) == (3, 2)


@pytest.mark.parametrize(
    ("rows", "summed_read", "unsummed"),
    [
        pytest.param(None, {"refusal": None, "stat_vars": 2}, False, id="sums"),
        pytest.param(
            _MISSING_MEMBER,
            {"refusal": "missing_members", "stat_vars": 2},
            True,
            id="missing-member",
        ),
    ],
)
def test_a_family_root_states_the_codes_the_route_gives_over_its_summed_read(
    monkeypatch: pytest.MonkeyPatch,
    rows: Sequence[_DoorRow] | None,
    summed_read: dict[str, object],
    unsummed: bool,
) -> None:
    """A root of two StatVars that names no groupby is read summed by the analysis route, and
    unsummed when that read refuses. Read unsummed every call refuses `stat_var_unresolved`.
    The facts state the codes the route gives over the read it makes.

    A step over a `stat_var_<axis>` column names that axis, so the route sums by it as well
    (`analysis_roots.implied_groupby`), while the facts state the read by `time_period` alone.
    Those shapes are compared only where that read sums.

    The version states that it serves no partial year, so its last year is complete and the
    facts state a rank and a growth ending there. The render and the read of the version both
    take that judgement, so the read finds the facts under the judged digest the render
    stored them under."""
    for module in (stored_reads, move_facts):
        monkeypatch.setattr(
            module, "served_partial_years", lambda _coverage, *, incomplete_after: frozenset()
        )
    client, facts, root = _door_mint(rows)
    trees = {"sum_all": _aggregate(root, group_by=["time_period"])}
    stated = {"sum_all": facts["sum_all"]}
    for role in facts["roles"]:
        column = role["column"]
        if unsummed and column.startswith("stat_var_"):
            continue
        trees[f"sum_over:{column}"] = _aggregate(root, group_by=[column, "time_period"])
        stated[f"sum_over:{column}"] = role["sum_over"]
    for at, call in enumerate(facts["calls"]):
        if unsummed and any(column.startswith("stat_var_") for column in _call_roles(call)):
            continue
        trees[f"{call['verb']}:{at}"] = _stated_tree(root, call)
        stated[f"{call['verb']}:{at}"] = call["code"]

    assert facts["summed_read"] == summed_read
    assert facts["periods"]["complete_through"] == facts["periods"]["last"]
    assert any(name.startswith("rank:") for name in stated)
    assert {name: _route_code(client, tree) for name, tree in trees.items()} == stated
    assert ("stat_var_unresolved" in stated.values()) is unsummed


_DEFAULT_MINT = {"format": "parquet", "bundle": False, "layout": "frame"}


def _flow_client() -> Any:
    """A client over the flow dataset of `test_exports`: two providers' flows to Kenya, each
    role a typed one, whose default enrichment adds its type and party cells."""
    store = FakeVersionRecordDatasetStore()
    return _client(
        graph=test_exports._graph(),
        sdmx_transport=test_exports._sdmx_transport(),
        version_store=store,
        head_writer=_FakeHeadStore(),
        code_index=test_exports._code_index(),
        coverage=test_exports._coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )


def _call_roles(call: dict[str, Any]) -> list[str]:
    """The role columns a stated call names."""
    arguments = call["arguments"]
    return [*arguments.get("rank_by", ()), *arguments.get("entity_by", ())]


def _stated_tree(root: dict[str, Any], call: dict[str, Any]) -> dict[str, Any]:
    """The analysis route's step of the stated `call` over `root`, sent with exactly its
    arguments."""
    return {"verb": call["verb"], "arguments": call["arguments"], "inputs": {"data": root}}


def _route_codes(client: Any, root: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    """The code the analysis route gives each shape the facts state, over `root`."""
    trees = {"sum_all": _aggregate(root, group_by=["time_period"])}
    for role in facts["roles"]:
        column = role["column"]
        trees[f"sum_over:{column}"] = _aggregate(root, group_by=[column, "time_period"])
    for at, call in enumerate(facts["calls"]):
        trees[f"{call['verb']}:{at}"] = _stated_tree(root, call)
    return {name: _route_code(client, tree) for name, tree in trees.items()}


def _stated_codes(facts: dict[str, Any]) -> dict[str, Any]:
    stated = {"sum_all": facts["sum_all"]}
    for role in facts["roles"]:
        stated[f"sum_over:{role['column']}"] = role["sum_over"]
    for at, call in enumerate(facts["calls"]):
        stated[f"{call['verb']}:{at}"] = call["code"]
    return stated


@pytest.mark.parametrize(
    ("columns", "stated"),
    [
        pytest.param({"columns": ["financingRecipient_type"]}, True, id="part-read-from-graph"),
        pytest.param({}, False, id="no-columns"),
        pytest.param(
            {"columns": ["financingRecipient_party_kind"]}, False, id="qualified-party-kind"
        ),
    ],
)
def test_a_file_of_the_default_mint_states_the_facts_of_its_default_enrichment(
    columns: dict[str, Any], stated: bool
) -> None:
    """A root that leaves its columns to the default reads the file of the default
    enrichment of its roles, which states the codes the analysis route gives over the root.
    A file minted with part of that enrichment states the same facts, the rest read for its
    cells, when its render read a name; one whose render read none, with no columns or with
    only party fields, which the code index fills, states none, so its mint reads no graph."""
    client = _flow_client()
    mint = _DATASETS["flow"].mint
    part = mint(client, {**_DEFAULT_MINT, **columns})
    enriched = mint(client, {**_DEFAULT_MINT, "enrichment": "default"})
    root = {"spec_id": part["definition"]["spec_id"], "content_version": part["content_version"]}

    facts = enriched["move_facts"]
    assert [role["column"] for role in facts["roles"]] == [
        "financingProvider",
        "financingRecipient",
    ]
    assert _route_codes(client, root, facts) == _stated_codes(facts)
    assert part.get("move_facts") == (facts if stated else None)


def test_a_file_naming_columns_outside_the_default_enrichment_states_no_move_facts() -> None:
    """A file whose columns name more than the default enrichment holds a frame no root that
    leaves its columns to the default reads, since every column outside the grammar's reads
    as a role."""
    minted = _DATASETS["flow"].mint(
        _flow_client(), {**_DEFAULT_MINT, "columns": ["financingProvider_label"]}
    )

    assert "move_facts" not in minted


_KENYA = "country/KEN"


_GNI = "GrossNationalIncome_Nominal_Fixture"


_GNI_PER_HEAD = "GrossNationalIncome_Nominal_PerCapita_Fixture"


def _off_index_stores(stat_var: str, denominator: str | None) -> dict[str, Any]:
    arcs: dict[str, tuple[str, ...]] = {
        "typeOf": ("StatisticalVariable",),
        "measuredProperty": ("grossNationalIncome",),
        "populationType": ("EconomicActivity",),
        "statType": ("measuredValue",),
    }
    if denominator is not None:
        arcs["measurementDenominator"] = (denominator,)
    graph = FakeMintGraphReader(
        arcs={stat_var: arcs, _KENYA: {"typeOf": ("Country",)}},
        facets={
            (stat_var, _KENYA): [
                Facet(
                    facet_id="facet1",
                    provenance_id="WorldBank",
                    measurement_method="dc-aggregate",
                    unit="USD",
                    obs_count=2,
                    earliest_date="2015",
                    latest_date="2016",
                )
            ]
        },
        labels={"WorldBank": "World Bank", _KENYA: "Kenya"},
    )
    body = (
        "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,observationAbout,unit,"
        "measurementMethod,observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,"
        "facetId\r\n"
    ) + "".join(
        f"dataflow,DC:DF_OBS(1.0.0),I,dcid:{stat_var},{_KENYA},USD,dc-aggregate,"
        f"NotApplicable,WorldBank,{year},{value},,facet1\r\n"
        for year, value in (("2015", "1.0e10"), ("2016", "1.1e10"))
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )
    )
    return {
        "graph": cast(GraphReader, graph),
        "sdmx": SdmxClient(base_url=test_exports._BASE_URL, transport=transport),
    }


def _off_index_mint(stat_var: str, *, first: dict[str, Any], served: list[dict[str, Any]]) -> Any:
    """The mint of `stat_var`, which reads `first` when called with no options, as the rig's
    own first mint is, and records every response in `served`."""

    def mint(client: Any, options: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = client.post(
            "/api/datasets",
            json={
                "schema_version": 1,
                "input": {
                    "kind": "statvar_set",
                    "statvars": [f"dcid:{stat_var}"],
                    "scope": {
                        "entities": {"observationAbout": [_KENYA]},
                        "facets": {
                            "provenance": {"ref": "WorldBank"},
                            "measurementMethod": {"ref": "dc-aggregate"},
                            "unit": {"ref": "USD"},
                        },
                    },
                },
                "options": first if options is None else options,
            },
        )
        assert resp.status_code == 200, resp.text
        served.append(resp.json())
        return resp.json()

    return mint


def _rendered_by(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The modules whose `render_and_store` renders, in call order."""
    calls: list[str] = []
    for module in (current,):
        original = module.render_and_store

        def spy(*args: Any, _name: str = module.__name__, _render: Any = original, **kw: Any):
            calls.append(_name)
            return _render(*args, **kw)

        monkeypatch.setattr(module, "render_and_store", spy)
    return calls


@pytest.mark.parametrize(
    ("stat_var", "denominator", "additive"),
    [
        pytest.param(_GNI, None, True, id="amount"),
        pytest.param(_GNI_PER_HEAD, "Count_Person", False, id="per_head"),
    ],
)
@pytest.mark.parametrize(
    ("first", "renderer"),
    [
        # The mint renders the frame file from the frame it stored.
        pytest.param(_FRAME, "dfo_apis.datasets.serving.reads.frame_rendering", id="mint"),
        # The mint renders a CSV, so the frame file renders later from the stored version.
        pytest.param(
            test_exports._BARE_FILE,
            "dfo_apis.datasets.serving.reads.frame_rendering",
            id="head_hit",
        ),
    ],
)
def test_a_pinned_stat_var_off_the_index_states_whether_its_values_add(
    monkeypatch: pytest.MonkeyPatch,
    stat_var: str,
    denominator: str | None,
    additive: bool,
    first: dict[str, Any],
    renderer: str,
) -> None:
    """The graph read of the pinned shape states its arcs in the trace, so a render at the
    mint and one from the stored version both read them."""
    served: list[dict[str, Any]] = []
    monkeypatch.setitem(
        _DATASETS,
        stat_var,
        _Dataset(
            stores=lambda: _off_index_stores(stat_var, denominator),
            mint=_off_index_mint(stat_var, first=first, served=served),
        ),
    )
    rendered_by = _rendered_by(monkeypatch)
    rig = _Rig("fetched", monkeypatch, dataset=stat_var)
    if first is not _FRAME:
        _DATASETS[stat_var].mint(rig.client, _FRAME)
    [resolved] = served[-1]["trace"]["resolved_stat_vars"]

    assert rendered_by[-1] == renderer
    assert (resolved["stat_type"], resolved["measurement_denominator"]) == (
        "measuredValue",
        denominator,
    )
    assert served[-1]["move_facts"]["additive_across_entities"] is additive
