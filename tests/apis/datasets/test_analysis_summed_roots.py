"""A request root of several StatVars read summed when no step over it names `stat_var`: the
groupby the planner implies from the words its steps name, a summable axis word naming the
`stat_var_<axis>` column a groupby keeps, the count of StatVars summed in the answer and the
derived record, and the refusal that names the summed read when no sum is read."""

from __future__ import annotations

import json
import logging
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Any, cast

import httpx
import pytest

from dfo_analysis_engine.spec.frame_ref import FrameRef as EngineFrameRef
from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.datasets import store_errors
from dfo_apis.datasets.admission import (
    ledger,
    pricing,
)
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.admission.pricing import Price, PriceKind
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.analysis.roots import heads as roots_heads
from dfo_apis.datasets.analysis.roots import planning as roots_planning
from dfo_apis.datasets.analysis.roots import recorded as roots_recorded
from dfo_apis.datasets.analysis.roots import (
    source as analysis_roots,
)
from dfo_apis.datasets.analysis.roots import version_facts
from dfo_apis.datasets.analysis.roots.source import LiveRootSource
from dfo_apis.datasets.analysis.runner import answers as runner_answers
from dfo_apis.datasets.analysis.runner import computing, verification
from dfo_apis.datasets.analysis.runner import (
    requests as analysis,
)
from dfo_apis.datasets.analysis.runner.computing import (
    merged_roots,
    plan_roots,
)
from dfo_apis.datasets.analysis.runner.planning import (
    PlannedRoot,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisRequest,
    DatasetRoot,
    LocatedRoot,
    ResolvedRoot,
    RootPin,
    SpecRoot,
    StoredHead,
)
from dfo_apis.datasets.doors.computed import analysis as analysis_door
from dfo_apis.datasets.doors.computed import analysis_routes
from dfo_apis.datasets.doors.computed.analysis import RunningAnalyses
from dfo_apis.datasets.doors.minting import definition
from dfo_apis.datasets.execution import verify
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render import render_and_store, renditions, streaming
from dfo_apis.datasets.render import reshape as render_module
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.heads import current as heads_current
from dfo_apis.datasets.serving.heads import head_freshness
from dfo_apis.datasets.serving.heads import heads as heads_heads
from dfo_apis.datasets.serving.operations.store import LiveOperationStore
from dfo_apis.datasets.serving.operations.submit import OperationSubmitted
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.serving.reads import (
    frame_rendering as current,
)
from dfo_apis.datasets.serving.reads import stored_reads
from dfo_apis.datasets.versions.manifests.manifest import stored_manifest
from dfo_apis.datasets.versions.storage import version_store as version_store_module
from dfo_apis.datasets.versions.storage.version_lister import LiveVersionLister
from dfo_apis.datasets.wire.records import versions as versions_module
from dfo_apis.maintenance import frame1_backfill
from dfo_apis.presentation.reads.newest_frames import DatasetsNewestFrames, NewestPending
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.dataset_records import snapshot
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.indexes.source_facts import method_status
from dfo_data_tools.materialise.vocabulary.trace import ResolvedStatVar
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from tests.apis.datasets._analysis_doubles import FakeRootSource
from tests.apis.datasets._deps_doubles import settings_with
from tests.apis.datasets._description_doubles import _FakeHeadStore, read_record
from tests.apis.datasets._frame_doubles import (
    FRAME1_PAST_DECODE_CAP,
    link_frame1_only,
    record_frame1_size,
    spy_on_requests,
)
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.minting import test_definition_door as definition_tests
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.apis.datasets.doors.minting.test_definition_door_groupby_collapse import (
    _hierarchical_code_index,
)
from tests.apis.datasets.doors.test_meta_doors import _operation
from tests.apis.datasets.serving.reads import test_serve_party_totals as party_totals
from tests.apis.datasets.serving.reads.test_serve_groupby_collapse import (
    _ALL_WITH_PARTIAL,
    _CSV_BODY,
    _IDENTITY,
    _MEMBER_A,
    _MEMBER_ARCS,
    _MEMBER_B,
    _RECIPIENT,
    _code_index,
    _code_index_no_summable_axis,
    _coverage_service,
    _graph,
    _mint,
    _sdmx_transport,
    _sole_member_sdmx_transport,
    _spec_id_and_sidecar,
    _spec_id_and_sidecar_sole_member,
)
from tests.apis.datasets.test_snapshot_lifecycle import _InventoryRecordingArtifactStore

_BARE = {"format": "parquet", "bundle": False, "layout": "frame"}
_SUMMED = {"by": ["time_period"], "op": "sum"}


def _two_axis_code_index() -> CodeIndex:
    """`_code_index` with a second summable axis, `otherAxis`, on which both members hold
    `OtherX`, so a sum keeping `testAxis` collapses `otherAxis` into a frame of its own."""
    base = _code_index()
    (declaration,) = base.declarations.values()
    return CodeIndex(
        stamp=base.stamp,
        declarations=(
            declaration,
            replace(declaration, code_system="otherAxis", plain_name="other axis"),
        ),
        codes=(
            *base.codes,
            CodeRow(
                dcid="OtherX",
                code_system="otherAxis",
                code="X",
                label="Other value X",
                synonyms=(),
                parent=None,
            ),
        ),
        statvars=tuple(
            replace(row, constraint_properties={**row.constraint_properties, "otherAxis": "OtherX"})
            for row in base.statvars
        ),
    )


def _two_axis_graph() -> FakeMintGraphReader:
    arcs = {**_MEMBER_ARCS, "constraintProperties": ("testAxis", "otherAxis")}
    return FakeMintGraphReader(
        arcs={
            _MEMBER_A: {**arcs, "testAxis": ("TestAxisA",), "otherAxis": ("OtherX",)},
            _MEMBER_B: {**arcs, "testAxis": ("TestAxisB",), "otherAxis": ("OtherX",)},
        },
        labels={"OECD_DAC2A": "OECD DAC2a", _RECIPIENT: "Kenya"},
    )


def _two_axis_spec_id_and_sidecar() -> tuple[str, dict]:
    other = {"property": "otherAxis", "binding": {"state": "set", "refs": ["OtherX"]}}
    identity = {**_IDENTITY, "slots": [*_IDENTITY["slots"], other]}
    recomputed = recompute_identity(identity)
    return recomputed.spec_id, {
        "schema_version": 1,
        "spec_id": recomputed.spec_id,
        "identity": identity,
    }


def _rig(
    *,
    code_index=None,
    sole: bool = False,
    two_axes: bool = False,
    sdmx_transport=None,
    settings=None,
    operation_store=None,
    task_client=None,
    task_creates=None,
    artifact_store=None,
    release=None,
):
    """A client over a minted dataset of two StatVars (one with `sole`), each 2020 value of one
    recipient, its version store, and the root naming that version with no enrichment. With
    `two_axes` its StatVars decode a second summable axis (`_two_axis_code_index`, unless
    `dfo_data_tools.indexes.code_index` is given). `operation_store` and `artifact_store` build the client's operation
    and artifact stores over the version store, and `task_client` and `task_creates` are its task
    client and task create pool. `release` is the client's release service."""
    store = FakeVersionRecordDatasetStore()
    if two_axes and code_index is None:
        code_index = _two_axis_code_index()
    client = _client(
        graph=_two_axis_graph() if two_axes else _graph(),
        sdmx_transport=sdmx_transport
        or (_sole_member_sdmx_transport() if sole else _sdmx_transport()),
        version_store=store,
        head_writer=_FakeHeadStore(),
        code_index=code_index or _hierarchical_code_index(),
        coverage=_coverage_service(stat_vars=(_MEMBER_A,) if sole else (_MEMBER_A, _MEMBER_B)),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
        settings=settings,
        operation_store=operation_store(store) if operation_store is not None else None,
        task_client=task_client,
        task_creates=task_creates,
        artifact_store=artifact_store(store) if artifact_store is not None else None,
        release=release,
    )
    if two_axes:
        spec_id, sidecar = _two_axis_spec_id_and_sidecar()
    elif sole:
        spec_id, sidecar = _spec_id_and_sidecar_sole_member()
    else:
        spec_id, sidecar = _spec_id_and_sidecar()
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)["content_version"]
    root = {"spec_id": spec_id, "content_version": raw, "rendering": {"columns": []}}
    return client, store, root


def _aggregate(data: dict, *, group_by: list[str]) -> dict:
    return {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": group_by},
        "inputs": {"data": data},
    }


def _filter(data: dict) -> dict:
    """A filter keeping every row from 2000 on."""
    return {
        "verb": "filter",
        "arguments": {
            "predicates": [
                {"kind": "ordered_threshold", "column": "time_period", "op": "gte", "value": "2000"}
            ]
        },
        "inputs": {"data": data},
    }


def _post(client, tree: dict) -> Any:
    return client.post("/api/datasets/analysis", json={"tree": tree})


def test_a_member_left_out_with_no_row_is_refused_over_http_with_its_name() -> None:
    client, _, root = _rig()
    tree = _aggregate(root, group_by=["time_period"])
    tree["arguments"]["leave_out"] = [{"column": "recipient", "values": ["dcid:country/ZZZ"]}]

    response = _post(client, tree)

    assert response.status_code == 422, response.text
    body = response.json()
    assert body["code"] == "left_out_member_absent"
    assert body["fix"]["parameter"] == "leave_out"
    assert body["fix"]["member"] == "country/ZZZ"


@pytest.mark.parametrize(
    ("counts", "refused"),
    [
        pytest.param([("testAxis", 100)], False, id="as-many-as-a-sum-takes"),
        pytest.param([("testAxis", 101)], True, id="one-more"),
        pytest.param(
            [("testAxis", 60), ("stat_var_testAxis", 60)], True, id="over-two-entries-of-a-column"
        ),
    ],
)
def test_a_list_of_too_many_members_is_refused_before_a_root_is_resolved(
    monkeypatch: pytest.MonkeyPatch, counts: list[tuple[str, int]], refused: bool
) -> None:
    client, _, root = _rig()
    resolved: list[Any] = []
    resolve = LiveRootSource.resolve

    def recording(self: LiveRootSource, root: Any, **kwargs: Any) -> Any:
        resolved.append(root)
        return resolve(self, root, **kwargs)

    monkeypatch.setattr(LiveRootSource, "resolve", recording)
    tree = _aggregate(root, group_by=["time_period"])
    tree["arguments"]["leave_out"] = [
        {"column": column, "values": ["TestAxisA"] * count} for column, count in counts
    ]

    response = _post(client, tree)

    assert (response.status_code, bool(resolved)) == ((422, False) if refused else (200, True))
    if refused:
        assert response.json()["code"] == "op_spec_invalid"


@pytest.mark.parametrize("kind", ["dataset", "spec"])
def test_an_aggregate_over_a_root_of_several_stat_vars_sums_them_when_it_is_read(
    kind: str,
) -> None:
    """A root naming no groupby, under steps that name no `stat_var`, is read summed over its
    StatVars. The ref and the recipe state the groupby, the answer and the derived record count
    the StatVars it summed, and the frame is the one a root stating that groupby computes."""
    client, store, root = _rig()
    if kind == "spec":
        root = {key: value for key, value in root.items() if key != "content_version"}

    response = _post(client, _aggregate(root, group_by=["recipient"]))
    stated = _post(
        client,
        _aggregate(
            {**root, "rendering": {"columns": [], "groupby": _SUMMED}}, group_by=["recipient"]
        ),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    (member,) = body["ref"]["members"]
    (read,) = member["roots"]
    assert read["rendering"] == {**_BARE, "groupby": _SUMMED}
    assert body["frame_content_version"] == stated.json()["frame_content_version"]
    assert stated.json()["stat_vars_summed"] == body["stat_vars_summed"]
    assert body["stat_vars_summed"] == [
        {"spec_id": root["spec_id"], "content_version": read["content_version"], "count": 2}
    ]
    assert body["rows"] == 1
    derived = client.get(
        f"/api/datasets/derived/{member['spec']['spec_id']}/{member['content_version']}"
    ).json()
    (record,) = derived["recipe"]["roots"]
    assert record["options"] == {**_BARE, "groupby": _SUMMED}
    description = read_record(
        store, subject_id=member["spec"]["spec_id"], content_version=member["content_version"]
    )
    assert description is not None and description.steps is not None
    retrieve = description.steps[0].model_dump(mode="json", exclude_unset=True)
    assert retrieve["op"] == "retrieve"
    assert retrieve["summed"]["count"] == 2
    assert sorted(one["ref"] for one in retrieve["summed"]["variables"]) == [_MEMBER_A, _MEMBER_B]


def test_a_summable_axis_word_keeps_the_axis_and_names_its_column() -> None:
    """A step naming the summable axis `testAxis` keeps it in the implied groupby, and the word
    names the `stat_var_testAxis` column the groupby keeps, so the sum splits by it."""
    client, _, root = _rig(two_axes=True)

    response = _post(client, _aggregate(root, group_by=["recipient", "testAxis"]))

    assert response.status_code == 200, response.text
    body = response.json()
    (read,) = body["ref"]["members"][0]["roots"]
    assert read["rendering"]["groupby"] == {"by": ["testAxis", "time_period"], "op": "sum"}
    assert body["rows"] == 2
    assert "stat_var_testAxis" in body["role_keys"]


def test_a_root_under_a_step_naming_stat_var_is_read_unsummed_and_refused_with_the_sum() -> None:
    """A filter naming `stat_var` keeps the root unsummed, so the aggregate over it refuses
    `stat_var_unresolved`, and the refusal names the summed read."""
    client, _, root = _rig()
    filtered = {
        "verb": "filter",
        "arguments": {
            "predicates": [
                {
                    "kind": "category_match",
                    "column": "stat_var",
                    "values": [f"dcid:{_MEMBER_A}", f"dcid:{_MEMBER_B}"],
                }
            ]
        },
        "inputs": {"data": root},
    }

    response = _post(client, _aggregate(filtered, group_by=["recipient"]))

    assert response.status_code == 422, response.text
    problem = response.json()
    assert problem["code"] == "stat_var_unresolved"
    assert problem["fix"]["groupby"] == _SUMMED
    assert "groupby_refused" not in problem["fix"]


def test_a_root_whose_sum_the_door_refuses_is_read_unsummed_and_names_the_refusal() -> None:
    """With no summable axis declared the datasets door refuses the implied sum
    `rollup_not_summable`, so the root is read unsummed and the engine refuses
    `stat_var_unresolved`, naming the door's precondition and no summed read, which would
    refuse again."""
    client, _, root = _rig(code_index=_code_index_no_summable_axis())

    response = _post(client, _aggregate(root, group_by=["recipient"]))

    assert response.status_code == 422, response.text
    problem = response.json()
    assert problem["code"] == "stat_var_unresolved"
    assert "groupby" not in problem["fix"]
    assert problem["fix"]["groupby_refused"] == [
        {
            "spec_id": root["spec_id"],
            "content_version": root["content_version"],
            "axis": "stat_var",
            "precondition": "no_summable_axis",
        }
    ]


def test_a_root_of_one_stat_var_keeps_its_recipe_ids() -> None:
    """A root of one StatVar is read as stated, with no implied sum: under two sets of path
    words it is one root, its record states no groupby, and the frame has the ids in
    `_SOLE_IDS`."""
    client, _, root = _rig(sole=True)
    tree = {
        "verb": "share_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {
            "data": _aggregate(root, group_by=["recipient", "time_period"]),
            "other": root,
        },
    }

    response = _post(client, tree)

    assert response.status_code == 200, response.text
    (member,) = response.json()["ref"]["members"]
    assert [read["rendering"] for read in member["roots"]] == [_BARE]
    assert response.json()["stat_vars_summed"] == []
    assert (member["spec"], member["content_version"]) == _SOLE_IDS


# The ids of this tree's frame at engine 0.9.2, minted from a read that states no groupby.
_SOLE_IDS = (
    {
        "spec_id": "ops_a85bf40200a5a7b1c77938e1358680fb",
        "recipe": {
            "normal_form_hash": "rnf_c7a657e19e68385b52e938965d1deee6",
            "replay_key": "rpk_867699e966f9b1270f7491b66c8b0ac0",
        },
    },
    "ocv_055b7520ce5695437ec816f87a96505e",
)


@pytest.mark.parametrize(
    ("verb", "arguments", "data", "other"),
    [
        pytest.param(
            "share_of",
            {"on": ["destination"]},
            {"destination", "crsPurpose"},
            {"destination"},
            id="share_of-sides-apart",
        ),
        pytest.param(
            "compare",
            {"on": {"destination": "recipient"}},
            {"destination", "crsPurpose"},
            {"recipient", "crsPurpose"},
            id="compare-inherits-the-words-above",
        ),
        pytest.param(
            "join",
            {"join_keys": ["destination"]},
            {"destination", "crsPurpose"},
            {"destination"},
            id="join-keys-name-both-sides",
        ),
        pytest.param(
            "join",
            {"join_keys": ["destination"], "right_keys": {"destination": "recipient"}},
            {"destination", "crsPurpose"},
            {"recipient"},
            id="right-keys-name-the-other-side",
        ),
    ],
)
def test_each_side_of_a_two_reading_step_gets_its_own_path_words(
    verb: str, arguments: dict, data: set[str], other: set[str]
) -> None:
    """The data side of a two-reading step reads the words above it and its own, the other side
    its own, and under `compare` and `sum_of` the words above it too. A join's `join_keys` key
    both sides unless `right_keys` names the other side's columns."""
    root = DatasetRoot(spec_id="spec_" + "a" * 32, content_version="cv_" + "1" * 32)
    two_sided = {
        "verb": verb,
        "arguments": arguments,
        "inputs": {
            "data": root.model_dump(),
            "other": SpecRoot(spec_id="spec_" + "a" * 32).model_dump(),
        },
    }
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["crsPurpose"]},
        "inputs": {"data": two_sided},
    }
    source = FakeRootSource(frames={}, newest={})

    _, roots = plan_roots(
        AnalysisRequest.model_validate({"tree": tree}), source=source, bounds=AnalysisBounds()
    )

    assert [planned.path_words for planned in roots] == [frozenset(data), frozenset(other)]
    assert all(isinstance(planned, PlannedRoot) for planned in roots)


def test_a_root_under_filters_alone_keeps_every_stat_var() -> None:
    """A filter selects rows and reads a frame of several StatVars, so a root under filters
    alone is read as stated: each StatVar keeps its row and the read states no groupby."""
    client, _, root = _rig()

    response = _post(client, _filter(_filter(root)))

    assert response.status_code == 200, response.text
    body = response.json()
    (read,) = body["ref"]["members"][0]["roots"]
    assert "groupby" not in read["rendering"]
    assert body["rows"] == 2
    assert body["stat_vars_summed"] == []


def test_an_inferred_sum_keeping_an_axis_is_the_stated_one() -> None:
    """The groupby the planner infers for a step naming `testAxis` is spelled as a caller
    following the refusal's summed read states it, so both read one rendering."""
    client, _, root = _rig(two_axes=True)
    stated = {
        **root,
        "rendering": {"columns": [], "groupby": {"by": ["time_period", "testAxis"], "op": "sum"}},
    }

    inferred = _post(client, _aggregate(root, group_by=["recipient", "testAxis"]))
    named = _post(client, _aggregate(stated, group_by=["recipient", "testAxis"]))

    assert inferred.status_code == named.status_code == 200, inferred.text
    (inferred_read,) = inferred.json()["ref"]["members"][0]["roots"]
    (named_read,) = named.json()["ref"]["members"][0]["roots"]
    assert inferred_read == named_read
    assert inferred.json()["ref"]["members"][0]["spec"] == named.json()["ref"]["members"][0]["spec"]


def test_a_refused_sum_logs_the_root_it_reads_unsummed(caplog: pytest.LogCaptureFixture) -> None:
    client, _, root = _rig(code_index=_code_index_no_summable_axis())

    with caplog.at_level(logging.INFO, logger="dfo_apis.datasets.analysis.roots.plans"):
        _post(client, _aggregate(root, group_by=["recipient"]))

    (fields,) = [
        getattr(record, JSON_FIELDS_ATTR)
        for record in caplog.records
        if getattr(record, JSON_FIELDS_ATTR, {}).get("event")
        == "datasets_analysis_root_sum_refused"
    ]
    assert fields == {
        "event": "datasets_analysis_root_sum_refused",
        "spec_id": root["spec_id"],
        "content_version": root["content_version"],
        "by": ["time_period"],
        "axis": "stat_var",
        "precondition": "no_summable_axis",
    }


_COLUMNS = ["provenance", "recipient", "recipient_type", "stat_var", "time_period", "unit", "value"]
_BY_AXIS = ["testAxis", "time_period"]


def _rendered(root: dict, **rendering: Any) -> dict:
    return {**root, "rendering": {"columns": [], **rendering}}


def _share(data: dict, other: dict) -> dict:
    return {
        "verb": "share_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {
            "data": _aggregate(data, group_by=["recipient", "time_period"]),
            "other": other,
        },
    }


def _stored(client, tree: dict) -> dict:
    """The derived root naming the frame `tree` stores."""
    response = _post(client, tree)
    assert response.status_code == 200, response.text
    (member,) = response.json()["ref"]["members"]
    return {"spec_id": member["spec"]["spec_id"], "content_version": member["content_version"]}


def _spellings(spelling: str, client, root: dict) -> tuple[dict, dict]:
    """A tree naming one root frame of `root` in one spelling, and the same tree with one
    reach of that frame spelled the way `spelling` names."""
    by_axis = {"by": _BY_AXIS, "op": "sum"}
    if spelling == "columns_reordered":
        stated = _rendered(root, columns=_COLUMNS)
        return _share(stated, stated), _share(_rendered(root, columns=_COLUMNS[::-1]), stated)
    if spelling == "groupby_by_reordered":
        stated = _rendered(root, groupby=by_axis)
        reordered = _rendered(root, groupby={**by_axis, "by": _BY_AXIS[::-1]})
        return _share(stated, stated), _share(reordered, stated)
    if spelling == "beside_a_stored_derivative":
        stated = _rendered(root, groupby=by_axis)
        derivative = _stored(client, _aggregate(stated, group_by=["recipient", "time_period"]))
        reordered = _rendered(root, groupby={**by_axis, "by": _BY_AXIS[::-1]})
        return _share(stated, derivative), _share(reordered, derivative)
    if spelling == "summed_on_read_beside_a_stated_sum":
        stated = _rendered(root, groupby=_SUMMED)
        return _share(stated, stated), _share(_rendered(root), stated)
    assert spelling == "spec_root_beside_its_version"
    spec_root = {"spec_id": root["spec_id"], "rendering": {"columns": []}}
    return _share(_rendered(root), _rendered(root)), _share(spec_root, _rendered(root))


@pytest.mark.parametrize(
    "spelling",
    [
        "columns_reordered",
        "groupby_by_reordered",
        "beside_a_stored_derivative",
        "summed_on_read_beside_a_stated_sum",
        "spec_root_beside_its_version",
    ],
)
def test_two_spellings_of_one_root_frame_are_one_root_under_one_replay_key(
    spelling: str,
) -> None:
    """Request roots that resolve to one root record are one root of the recipe, however the
    request spells them: columns or `groupby.by` in another order, a stated rendering beside a
    stored recipe's root, a sum read for the steps beside the same sum stated, a Spec root beside
    the version it reads. Both trees then name one frame pair under one replay key, so the
    second stores nothing that diverges from the first."""
    client, _, root = _rig(two_axes=True)
    canonical, respelled = _spellings(spelling, client, root)

    answers = [_post(client, tree) for tree in (canonical, respelled)]

    assert [answer.status_code for answer in answers] == [200, 200], answers[1].text
    members = [answer.json()["ref"]["members"][0] for answer in answers]
    assert members[0]["spec"] == members[1]["spec"]
    assert members[0]["content_version"] == members[1]["content_version"]
    keys = [member["spec"]["recipe"]["replay_key"] for member in members]
    assert keys[0] == keys[1]
    for member in members:
        derived = client.get(
            f"/api/datasets/derived/{member['spec']['spec_id']}/{member['content_version']}"
        ).json()
        assert len(derived["recipe"]["roots"]) == 1


def test_a_root_merged_under_two_word_sets_keeps_the_refused_sum() -> None:
    """One root read unsummed under `stat_var` words and again after the door refused its sum
    is one root, and the refusal over it names the refused sum."""
    client, _, root = _rig(code_index=_code_index_no_summable_axis())
    tree = {
        "verb": "share_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {
            "data": _aggregate(root, group_by=["recipient", "stat_var"]),
            "other": _aggregate(root, group_by=["recipient"]),
        },
    }

    response = _post(client, tree)

    assert response.status_code == 422, response.text
    problem = response.json()
    assert problem["code"] == "stat_var_unresolved"
    assert [one["axis"] for one in problem["fix"]["groupby_refused"]] == ["stat_var"]


def test_a_merged_root_keeps_the_by_its_refused_sum_is_logged_with() -> None:
    """A root read unsummed and the same root read after the door refused its sum, merged into
    one, keep the refusal with the `by` its `datasets_analysis_root_sum_refused` line names
    (conformance C121a)."""
    root = DatasetRoot(spec_id=f"spec_{'a' * 32}", content_version=f"cv_{'b' * 32}")
    pair = EngineFrameRef(spec_id=root.spec_id, content_version=root.content_version)
    unsummed = ResolvedRoot(frame=pair, dataset=pair, record={}, rendering={})
    refused = replace(
        unsummed,
        sum_refused={"axis": "stat_var", "precondition": "no_summable_axis"},
        sum_refused_by=("time_period",),
    )
    working = {"verb": "share_of", "inputs": {"data": {"root": 0}, "other": {"root": 1}}}

    _, (merged,) = merged_roots(working, [unsummed, refused])

    assert (merged.sum_refused, merged.sum_refused_by) == (
        refused.sum_refused,
        refused.sum_refused_by,
    )


def _one_record_twice() -> tuple[ResolvedRoot, dict[str, Any]]:
    root = DatasetRoot(spec_id=f"spec_{'a' * 32}", content_version=f"cv_{'b' * 32}")
    pair = EngineFrameRef(spec_id=root.spec_id, content_version=root.content_version)
    record = {"schema_version": 1, "frame": pair.model_dump(), "dataset": pair.model_dump()}
    working = {"verb": "share_of", "inputs": {"data": {"root": 0}, "other": {"root": 1}}}
    return ResolvedRoot(frame=pair, dataset=pair, record=record, rendering={}), working


@pytest.mark.parametrize("pinned_first", [True, False], ids=["pinned-first", "unpinned-first"])
def test_a_pinned_and_an_unpinned_root_of_one_record_stay_two(pinned_first: bool) -> None:
    """The pin refuses a replaced file and keys the answer (`request_key`), so a root pinning a
    file is never folded into one of the same record that pins none, whichever comes first."""
    unpinned, working = _one_record_twice()
    pin = RootPin(
        spec_id=unpinned.dataset.spec_id,
        content_version=unpinned.dataset.content_version,
        artifact_digest="sha256:" + "c" * 64,
    )
    pinned = replace(unpinned, pinned=pin)
    roots = [pinned, unpinned] if pinned_first else [unpinned, pinned]

    _, merged = merged_roots(working, roots)

    assert [root.pinned for root in merged] == [root.pinned for root in roots]
    alike = replace(unpinned, pinned=pin, record={**unpinned.record, "read_options": {}})
    assert len(merged_roots(working, [pinned, alike])[1]) == 1


def test_a_merged_root_keeps_the_stored_head_either_resolved_to() -> None:
    """A Spec root under `latest: "stored"` beside the version it resolved to is one root that
    still names the head (`ResolvedRoot.head`)."""
    named, working = _one_record_twice()
    head = StoredHead(
        spec_id=named.dataset.spec_id,
        content_version=named.dataset.content_version,
        freshness="current",
    )

    _, (merged,) = merged_roots(working, [named, replace(named, head=head)])

    assert merged.head == head


def test_two_request_roots_needing_one_rendering_are_bounded_and_made_once() -> None:
    """Two spellings of one root whose rendering a verification makes in memory read one
    frame once merged, so the row bound counts it once and the rendering is made once."""
    spec_id, content_version = f"spec_{'a' * 32}", f"cv_{'b' * 32}"
    pair = EngineFrameRef(spec_id=spec_id, content_version=content_version)
    made = ResolvedRoot(
        frame=pair, dataset=pair, record={"dataset": pair.model_dump()}, rendering={}
    )
    reads: list[int] = []

    def read() -> ResolvedRoot:
        reads.append(1)
        return made

    def needed() -> analysis.RenderNeeded:
        return analysis.RenderNeeded(
            spec_id=spec_id,
            content_version=content_version,
            rows=60,
            options={"groupby": {"by": ["time_period"], "op": "sum"}},
            read=read,
        )

    staged = [
        (PlannedRoot(root=DatasetRoot(spec_id=spec_id, content_version=content_version)), needed()),
        (PlannedRoot(root=SpecRoot(spec_id=spec_id)), needed()),
    ]

    verification.bounded(staged, cap=100)

    class Locating:
        def locate(self, root: ResolvedRoot) -> LocatedRoot:
            return LocatedRoot.of(root)

    located = verification.made_in_memory(
        staged,
        source=cast("analysis.RootSource", Locating()),
        unavailable=verification.Unavailable(),
    )
    assert (len(located), len(reads)) == (2, 1)


def test_a_spec_root_under_two_word_sets_reads_one_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Spec root reached under two sets of words, its head past the window its records
    serve, settles its dataset's head once, naming no rendering, and is read in each summed
    rendering the settled version's trace implies, so one request reads one version of the
    dataset."""
    client, _, root = _rig(two_axes=True)
    spec_root = {"spec_id": root["spec_id"], "rendering": root["rendering"]}
    assert _post(client, _filter(spec_root)).status_code == 200
    settle = roots_heads.settle_head
    settles: list[str] = []

    def counted(**kwargs: Any) -> str:
        settles.append(settle(**kwargs))
        return settles[-1]

    monkeypatch.setattr(roots_heads, "fresh_head_version", lambda *_, **__: None)
    monkeypatch.setattr(roots_heads, "settle_head", counted)
    tree = {
        "verb": "share_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {
            "data": _aggregate(spec_root, group_by=["recipient", "testAxis"]),
            "other": _aggregate(spec_root, group_by=["recipient"]),
        },
    }

    response = _post(client, tree)

    assert response.status_code == 200, response.text
    assert settles == [root["content_version"]]
    reads = response.json()["ref"]["members"][0]["roots"]
    assert [read["rendering"]["groupby"]["by"] for read in reads] == [
        ["testAxis", "time_period"],
        ["time_period"],
    ]
    assert len({read["content_version"] for read in reads}) == 2
    derived = response.json()["derived_roots"]
    assert len(derived) == 2
    assert {one["base_content_version"] for one in derived} == {root["content_version"]}


@pytest.mark.parametrize("stated", [False, True], ids=["inferred", "stated"])
def test_a_version_whose_trace_counts_no_observations_is_summed_by_its_frame(
    monkeypatch: pytest.MonkeyPatch, stated: bool
) -> None:
    """A version minted before traces counted each StatVar's observations is read summed when
    its stored frame holds several StatVars, and the answer counts the StatVars the sum
    added, inferred or stated. The frame's `stat_var` column is read once, and alone."""
    monkeypatch.setattr(
        ResolvedStatVar,
        "as_trace_entry",
        lambda self: {"ref": self.ref, "roles": list(self.roles)},
    )
    client, _, root = _rig()
    if stated:
        root = {**root, "rendering": {"columns": [], "groupby": _SUMMED}}
    projected: list[object] = []
    read = store_errors.formats.read_canonical_frame_table

    def counted(data: bytes, *, columns=None):
        projected.append(columns)
        return read(data, columns=columns)

    monkeypatch.setattr(store_errors.formats, "read_canonical_frame_table", counted)

    response = _post(client, _aggregate(root, group_by=["recipient"]))

    assert response.status_code == 200, response.text
    body = response.json()
    assert [summed["count"] for summed in body["stat_vars_summed"]] == [2]
    assert body["rows"] == 1
    assert projected == [["stat_var"]]


@pytest.mark.parametrize("latest", [False, True, "stored"])
def test_the_frame_an_old_trace_is_counted_from_is_read_under_a_reservation(
    monkeypatch: pytest.MonkeyPatch, latest: bool | str
) -> None:
    """The stored frame whose `stat_var` cells name an old trace's StatVars is read inside a
    ledger reservation."""
    monkeypatch.setattr(
        ResolvedStatVar,
        "as_trace_entry",
        lambda self: {"ref": self.ref, "roles": list(self.roles)},
    )
    client, _, root = _rig()
    held: list[bool] = []
    distinct = version_facts.stored_frame_distinct

    def recorded(data: bytes, **kwargs: Any) -> list[object]:
        held.append(ledger.held_reservation_var.get() is not None)
        return distinct(data, **kwargs)

    monkeypatch.setattr(version_facts, "stored_frame_distinct", recorded)

    response = client.post(
        "/api/datasets/analysis",
        json={"tree": _aggregate(root, group_by=["recipient"]), "latest": latest},
    )

    assert response.status_code == 200, response.text
    assert held
    assert all(held), held


def test_a_version_whose_trace_counts_no_observations_and_whose_frame_is_gone_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the stored frame gone, the StatVars of an old trace are its resolved list, and the
    sum that needs the frame refuses as an expired root does, never a server error."""
    monkeypatch.setattr(
        ResolvedStatVar,
        "as_trace_entry",
        lambda self: {"ref": self.ref, "roles": list(self.roles)},
    )
    client, _, root = _rig()

    def gone(self, *, artifact_digest: str, tier: object) -> bytes:
        raise ArtifactNotFoundError(digest=artifact_digest, tier=tier)

    monkeypatch.setattr(_InventoryRecordingArtifactStore, "get", gone)

    response = _post(client, _aggregate(root, group_by=["recipient"]))

    assert response.status_code == 410, response.text
    assert response.json()["code"] == "artifact_expired"


def test_a_version_whose_trace_counts_no_observations_past_the_fold_bound_decodes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counting the StatVars of an old trace from a stored frame past `groupby_fold_max_rows`,
    the bound of the sum that would read it, refuses on the frame's Parquet row count before
    any of its cells is decoded."""
    monkeypatch.setattr(
        ResolvedStatVar,
        "as_trace_entry",
        lambda self: {"ref": self.ref, "roles": list(self.roles)},
    )
    client, _, root = _rig(
        settings=settings_with(
            DatasetsBuildSettings.from_env(), update={"groupby_fold_max_rows": 1}
        )
    )
    decoded: list[object] = []
    read = store_errors.formats._checked_canonical_table

    def counted(data: bytes, *, columns, dictionary: bool):
        decoded.append(columns)
        return read(data, columns=columns, dictionary=dictionary)

    monkeypatch.setattr(store_errors.formats, "_checked_canonical_table", counted)

    response = _post(client, _aggregate(root, group_by=["recipient"]))

    assert response.status_code == 422, response.text
    assert response.json()["code"] == "over_ceiling"
    assert decoded == []


@pytest.mark.parametrize("cause", ["old_trace", "refused_sum"])
def test_a_repeat_after_a_first_read_counted_or_refused_a_sum_keys_from_records(
    monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    """The first read of a version whose trace counts no observations counts its StatVars from
    its stored frame, and the first read of an implied sum the door refuses folds it, each on
    an analysis thread, which records what it found on the version's records. A repeat then
    keys on the key executor from records alone, rendering nothing, and a stored answer
    answers there."""
    if cause == "old_trace":
        monkeypatch.setattr(
            ResolvedStatVar,
            "as_trace_entry",
            lambda self: {"ref": self.ref, "roles": list(self.roles)},
        )
    client, _, root = _rig(
        code_index=_code_index_no_summable_axis() if cause == "refused_sum" else None
    )
    keyed: list[bool] = []
    key_job = analysis_routes.key_job

    def keying(**kwargs: Any) -> Any:
        result = key_job(**kwargs)
        keyed.append(result.prepared is not None)
        return result

    monkeypatch.setattr(analysis_routes, "key_job", keying)
    tree = _aggregate(root, group_by=["recipient"])
    first = _post(client, tree)
    work = _count_work(monkeypatch)
    again = _post(client, tree)

    assert first.status_code == again.status_code, again.text
    assert again.status_code == (200 if cause == "old_trace" else 422), again.text
    assert keyed == [False, True]
    assert work["render_stored_rendering"] == 0
    if cause == "old_trace":
        assert again.json() == first.json()
        assert work == Counter()
    else:
        assert again.json()["fix"] == first.json()["fix"]


@pytest.mark.parametrize("case", ["readable", "past_decode_bound", "object_missing"])
def test_the_frame1_backfill_records_an_old_trace_s_stat_vars_so_no_read_counts_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    """A version whose trace counts no observations, with no StatVars recorded and a stored
    frame a read could serve, is planned by `backfill-frame1 --dry-run` and fails `--verify`,
    naming it, and the dry run counts each case as the verify does. The run records its StatVars from the frame's `stat_var` column, after which the
    verify passes, and a request summing the version reads its StatVars from records, counting
    none from the frame. A version recording more rows than the run reads, or whose frame has
    no object in its bucket, is named unreadable with its reason by the verify and the run, and
    fails neither."""
    _old_trace(monkeypatch)
    stores: list[_InventoryRecordingArtifactStore] = []
    init = _InventoryRecordingArtifactStore.__init__

    def kept(self: _InventoryRecordingArtifactStore, **kwargs: Any) -> None:
        init(self, **kwargs)
        stores.append(self)

    monkeypatch.setattr(_InventoryRecordingArtifactStore, "__init__", kept)
    client, store, root = _rig()
    (artifact_store,) = stores
    if case == "object_missing":
        frame = renditions.servable_frame_location(
            LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW).read_artifact_locations(
                root["spec_id"], root["content_version"]
            ),
            now=datetime.now(UTC),
        )
        assert frame is not None
        artifact_store._objects.pop((frame.artifact_digest, frame.tier))
    backfill = partial(
        frame1_backfill.run_backfill_frame1,
        store=store,
        artifact_store=artifact_store,
        max_rows=1 if case == "past_decode_bound" else None,
    )
    capsys.readouterr()

    before = backfill(verify=True)
    backfill(dry_run=True)
    failed = backfill()
    after = backfill(verify=True)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    readable = case == "readable"
    assert (before, failed, after) == (int(readable), 0, 0)
    assert [
        line["content_version"]
        for line in lines
        if line["event"] == "datasets_frame1_backfill_stat_vars_unrecorded"
    ] == [root["content_version"]] * readable
    unreadable = [
        (line["severity"], line["reason"])
        for line in lines
        if line["event"] == "datasets_frame1_backfill_stat_vars_unreadable"
    ]
    assert unreadable == ([] if readable else [("WARNING", case)] * 3)
    assert not [line for line in lines if line["event"] == "datasets_frame1_backfill_failed"]
    assert [
        (line["stat_vars_unrecorded"], line["stat_vars_unreadable"])
        for line in lines
        if line["event"] == "datasets_frame1_backfill_verified"
    ] == [(int(readable), int(not readable)), (0, int(not readable))]
    (planned,) = [line for line in lines if line["event"] == "datasets_frame1_backfill_planned"]
    assert (planned["stat_vars_unrecorded"], planned["stat_vars_unreadable"]) == (
        int(readable),
        int(not readable),
    )
    (run,) = [line for line in lines if line["event"] == "datasets_frame1_backfilled"]
    assert (run["stat_vars_recorded"], run["stat_vars_unreadable"]) == (
        int(readable),
        int(not readable),
    )
    if case == "object_missing":
        return
    counts: list[str] = []
    count = version_facts.VersionFacts.stored_stat_vars

    def counted(
        self: version_facts.VersionFacts, spec_id: str, *args: Any, **kwargs: Any
    ) -> list[str]:
        counts.append(spec_id)
        return count(self, spec_id, *args, **kwargs)

    monkeypatch.setattr(version_facts.VersionFacts, "stored_stat_vars", counted)

    response = _post(client, _aggregate(root, group_by=["recipient"]))

    assert response.status_code == 200, response.text
    assert [summed["count"] for summed in response.json()["stat_vars_summed"]] == [2]
    assert counts == ([] if readable else [root["spec_id"]])


def test_a_run_keys_a_root_waiting_on_its_stat_vars_without_its_fewest_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run's keying stops at a root whose StatVars only its frame names (`StatVarsNeeded`)
    and bounds nothing by its rows, so it reads no recorded version for the fewest rows
    (`RootPlanner.fewest_rows`)."""
    monkeypatch.setattr(
        ResolvedStatVar,
        "as_trace_entry",
        lambda self: {"ref": self.ref, "roles": list(self.roles)},
    )
    client, _, root = _rig()
    keying = threading.local()
    key_job = analysis_routes.key_job

    def keyed(**kwargs: Any) -> Any:
        keying.on = True
        try:
            return key_job(**kwargs)
        finally:
            keying.on = False

    monkeypatch.setattr(analysis_routes, "key_job", keyed)
    needed: list[bool] = []

    class Needed(analysis.StatVarsNeeded):
        def __init__(self, **kwargs: Any) -> None:
            needed.append(getattr(keying, "on", False))
            super().__init__(**kwargs)

    monkeypatch.setattr(analysis_roots, "StatVarsNeeded", Needed)
    fewest: list[bool] = []
    fewest_rows = roots_planning.RootPlanner.fewest_rows

    def counted(self: Any, resolution: Any) -> int:
        fewest.append(getattr(keying, "on", False))
        return fewest_rows(self, resolution)

    monkeypatch.setattr(roots_planning.RootPlanner, "fewest_rows", counted)

    response = _post(client, _aggregate(root, group_by=["recipient"]))

    assert response.status_code == 200, response.text
    assert True in needed
    assert True not in fewest


def _reclassified(monkeypatch: pytest.MonkeyPatch) -> None:
    """Class one more measurement method as estimated, a change the sum's fold reads
    (`method_status.method_status_classes`)."""
    status = method_status.method_status()
    monkeypatch.setattr(
        method_status,
        "method_status",
        lambda: replace(status, classes={**status.classes, "Imputed": "estimated"}),
    )


def _next_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(version_facts, "SUM_FOLD_VERSION", version_facts.SUM_FOLD_VERSION + 1)


@pytest.mark.parametrize(
    "change",
    [pytest.param(_next_fold, id="fold"), pytest.param(_reclassified, id="classification")],
)
def test_a_refused_sum_recorded_under_an_earlier_fold_is_folded_again(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[pytest.MonkeyPatch], None]
) -> None:
    """A refusal recorded under one version of the sum's fold (`SUM_FOLD_VERSION`), or under
    one classification of measurement methods, is not read under another, so a fold whose
    preconditions changed folds the sum again in place of keying the root unsummed from the
    earlier refusal."""
    client, _, root = _rig(code_index=_code_index_no_summable_axis())
    keyed: list[bool] = []
    key_job = analysis_routes.key_job

    def keying(**kwargs: Any) -> Any:
        result = key_job(**kwargs)
        keyed.append(result.prepared is not None)
        return result

    monkeypatch.setattr(analysis_routes, "key_job", keying)
    tree = _aggregate(root, group_by=["recipient"])
    assert _post(client, tree).status_code == 422
    change(monkeypatch)

    again = _post(client, tree)

    assert again.status_code == 422, again.text
    assert keyed == [False, False]


@pytest.mark.parametrize("route", ["analysis", "anchor"])
def test_a_summed_root_names_the_dataset_version_its_rendering_derives_from(route: str) -> None:
    """A summed rendering answers a version of its own. The answer and the anchor name, beside
    it, the dataset version it derives from, so a caller holding that version, as an anchor
    records it, matches the rendering to it."""
    client, _, root = _rig()
    summed = {**root, "rendering": {"columns": [], "groupby": _SUMMED}}
    if route == "anchor":
        populations = [{"spec_id": root["spec_id"], "bindings": {}}]
        response = client.post(
            "/api/datasets/analysis/anchor", json={"roots": [summed], "populations": populations}
        )
    else:
        response = _post(client, _aggregate(root, group_by=["recipient"]))

    assert response.status_code == 200, response.text
    (read,) = response.json()["roots" if route == "anchor" else "derived_roots"]
    assert read["spec_id"] == root["spec_id"]
    assert read["content_version"] != root["content_version"]
    assert read["base_content_version"] == root["content_version"]


def _above(data: dict, threshold: float) -> dict:
    """A filter keeping the rows whose value is above `threshold`."""
    return {
        "verb": "filter",
        "arguments": {
            "predicates": [
                {"kind": "ordered_threshold", "column": "value", "op": "gt", "value": threshold}
            ]
        },
        "inputs": {"data": data},
    }


def test_a_value_filter_under_a_sum_reads_as_a_saved_filter_does() -> None:
    """The two StatVars hold 1,000 and 500. A value threshold keeps observations, so it runs
    on the StatVars' own rows inline as it does saved: the sum over 750 is 1,000 both ways."""
    client, _, root = _rig()

    inline = _post(client, _aggregate(_above(root, 750.0), group_by=["recipient"]))
    saved = _post(client, _above(root, 750.0))
    assert saved.status_code == 200, saved.text
    over_saved = _post(client, _aggregate({"ref": saved.json()["ref"]}, group_by=["recipient"]))

    assert inline.status_code == over_saved.status_code == 200, (inline.text, over_saved.text)
    assert inline.json()["frame_content_version"] == over_saved.json()["frame_content_version"]
    assert inline.json()["stat_vars_summed"] == []


@pytest.mark.parametrize("word", ["testAxis", "stat_var_testAxis"])
def test_grouping_by_the_only_summable_axis_reads_one_row_per_axis_value(word: str) -> None:
    """The frame's one summable axis is kept, so the sum adds nothing: each axis value holds
    one StatVar. The read is still the single-measure frame keyed by that axis, so an
    aggregate by it answers one row per value. A re-key sums nothing, so the answer counts no
    StatVars summed and the version's record holds no `sum_variables` step."""
    client, store, root = _rig()

    response = _post(client, _aggregate(root, group_by=[word]))

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["rows"] == 2
    assert "stat_var_testAxis" in body["role_keys"]
    assert body["stat_vars_summed"] == []
    (derived,) = body["derived_roots"]
    record = read_record(
        store, subject_id=derived["spec_id"], content_version=derived["content_version"]
    )
    assert record is not None and record.steps is not None
    assert "sum_variables" not in [step.op for step in record.steps]


def test_a_revoked_stale_head_reads_the_version_its_rebuild_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The head names a version since revoked and past its age, and the source now holds
    other values. A Spec root reads the rebuilt version, summed, as a root of a dataset with
    no head does; a root pinned to the revoked version still refuses."""
    body = {"text": _CSV_BODY}
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            text=body["text"],
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )
    )
    client, store, root = _rig(sdmx_transport=transport)
    spec_root = {"spec_id": root["spec_id"], "rendering": root["rendering"]}
    assert _post(client, _filter(spec_root)).status_code == 200
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, %s, %s)",
            (root["spec_id"], root["content_version"], "takedown", "2026-01-01T00:00:00+00:00"),
        )
    body["text"] = _CSV_BODY.replace(",2020,1000,", ",2020,600,")
    monkeypatch.setattr(head_freshness, "head_is_fresh", lambda head, *, now, deps: False)
    monkeypatch.setattr(head_freshness, "max_age", lambda head, *, deps: timedelta(0))

    fresh = _post(client, _aggregate(spec_root, group_by=["recipient"]))
    pinned = _post(client, _aggregate(root, group_by=["recipient"]))

    assert fresh.status_code == 200, fresh.text
    (read,) = fresh.json()["ref"]["members"][0]["roots"]
    assert read["rendering"] == {**_BARE, "groupby": _SUMMED}
    assert [summed["count"] for summed in fresh.json()["stat_vars_summed"]] == [2]
    assert pinned.status_code == 410, pinned.text
    assert pinned.json()["code"] == "snapshot_revoked"


def test_a_later_newest_root_of_a_dataset_whose_frame_expired_is_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two readings of one Spec root, with the head's stored frame expired. The head is settled
    once, its rebuild storing the frame again, and both roots render from the version it read,
    so neither root refuses as expired."""
    client, _, root = _rig(two_axes=True)
    spec_root = {"spec_id": root["spec_id"], "rendering": root["rendering"]}
    assert _post(client, _filter(spec_root)).status_code == 200
    cutoff = datetime.now(UTC)
    expired = {"frame": True}
    monkeypatch.setattr(
        snapshot,
        "working_tier_expired",
        lambda stored_at, *, now: expired["frame"] and stored_at <= cutoff,
    )
    settle = roots_heads.settle_head
    settles: list[str] = []

    def settled(**kwargs: Any) -> str:
        version = settle(**kwargs)
        settles.append(version)
        # The live store uploads bytes past retention again (`LiveArtifactStore.put`); the
        # double keeps the frame's first location, so the rebuild's frame is made servable here.
        expired["frame"] = False
        return version

    monkeypatch.setattr(roots_heads, "settle_head", settled)
    tree = {
        "verb": "share_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {
            "data": _aggregate(spec_root, group_by=["recipient", "testAxis"]),
            "other": _aggregate(spec_root, group_by=["recipient"]),
        },
    }

    response = _post(client, tree)

    assert response.status_code == 200, response.text
    assert settles == [root["content_version"]]


def test_a_head_whose_stored_frame_aged_out_renews_it_and_builds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh head whose stored frame has aged out of the working tier while its object
    survives is kept at settle: the frame renews in place from its linked object and the root
    reads the head's version, with no rebuild from the graph."""
    client, store, root = _rig()
    spec_root = {"spec_id": root["spec_id"], "rendering": root["rendering"]}
    assert _post(client, _filter(spec_root)).status_code == 200
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest IN ("
            "SELECT artifact_digest FROM datasets.version_artifact "
            "WHERE content_version = %s AND rendering = %s::jsonb)",
            ("2000-01-01T00:00:00+00:00", root["content_version"], json.dumps({"format": "frame"})),
        )
    materialised: list[str] = []
    serve = heads_heads.serve_spec

    def serving(**kwargs: Any) -> Any:
        kwargs["on_materialised"] = materialised.append
        return serve(**kwargs)

    monkeypatch.setattr(heads_heads, "serve_spec", serving)
    monkeypatch.setattr(definition, "serve_spec", serving)

    response = _post(client, _aggregate(spec_root, group_by=["recipient", "stat_var"]))

    assert response.status_code == 200, response.text
    assert materialised == []
    locations = LiveSnapshotReader(
        store=store, facts_stamp=EVERY_FACTS_ROW
    ).read_artifact_locations(root["spec_id"], root["content_version"])
    assert renditions.servable_frame_location(locations, now=datetime.now(UTC)) is not None


def test_an_aged_head_whose_year_coverage_was_never_counted_rebuilds_without_renewing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A head of one year whose year coverage was never counted rebuilds at settle, so its
    aged-out stored frame is not renewed first."""
    client, store, root = _rig()
    spec_root = {"spec_id": root["spec_id"], "rendering": root["rendering"]}
    assert _post(client, _filter(spec_root)).status_code == 200
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest IN ("
            "SELECT artifact_digest FROM datasets.version_artifact "
            "WHERE content_version = %s AND rendering = %s::jsonb)",
            ("2000-01-01T00:00:00+00:00", root["content_version"], json.dumps({"format": "frame"})),
        )
    monkeypatch.setattr(head_freshness, "year_coverage_counted", lambda _coverage: False)
    renewed: list[str] = []
    renew = heads_current.renew_location

    def renewing(**kwargs: Any) -> Any:
        renewed.append(kwargs["content_version"])
        return renew(**kwargs)

    monkeypatch.setattr(heads_current, "renew_location", renewing)
    materialised: list[str] = []
    serve = heads_heads.serve_spec

    def serving(**kwargs: Any) -> Any:
        kwargs["on_materialised"] = materialised.append
        return serve(**kwargs)

    monkeypatch.setattr(heads_heads, "serve_spec", serving)
    monkeypatch.setattr(definition, "serve_spec", serving)

    response = _post(client, _aggregate(spec_root, group_by=["recipient", "stat_var"]))

    assert response.status_code == 200, response.text
    assert materialised
    assert renewed == []


def _lose_frame_object(monkeypatch: pytest.MonkeyPatch, store: Any, root: dict) -> str:
    """Make the stored frame object of `root`'s version unreadable while its link stays
    servable, until a write of the same bytes stores it again. Returns its digest."""
    locations = LiveSnapshotReader(
        store=store, facts_stamp=EVERY_FACTS_ROW
    ).read_artifact_locations(root["spec_id"], root["content_version"])
    frame = renditions.servable_frame_location(locations, now=datetime.now(UTC))
    assert frame is not None
    digest = frame.artifact_digest
    lost = {digest}
    get, put = _InventoryRecordingArtifactStore.get, _InventoryRecordingArtifactStore.put

    def getting(self, *, artifact_digest: str, tier: object) -> bytes:
        if artifact_digest in lost:
            raise ArtifactNotFoundError(digest=artifact_digest, tier=tier)
        return get(self, artifact_digest=artifact_digest, tier=tier)

    def putting(self, data: bytes, **kwargs: Any) -> Any:
        stored = put(self, data, **kwargs)
        lost.discard(stored.digest)
        return stored

    monkeypatch.setattr(_InventoryRecordingArtifactStore, "get", getting)
    monkeypatch.setattr(_InventoryRecordingArtifactStore, "put", putting)
    return digest


def test_a_fresh_head_whose_frame_object_is_gone_rebuilds_and_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh head whose stored frame is linked and servable but whose object is gone, read in
    a rendering not yet made, is settled again with that frame known unusable: the head
    rebuilds, storing the frame again, and the request answers 200."""
    client, store, root = _rig()
    spec_root = {"spec_id": root["spec_id"], "rendering": root["rendering"]}
    _lose_frame_object(monkeypatch, store, root)
    materialised: list[str] = []
    serve = heads_heads.serve_spec

    def serving(**kwargs: Any) -> Any:
        kwargs["on_materialised"] = materialised.append
        return serve(**kwargs)

    monkeypatch.setattr(heads_heads, "serve_spec", serving)
    monkeypatch.setattr(definition, "serve_spec", serving)

    response = _post(client, _aggregate(spec_root, group_by=["recipient"]))

    assert response.status_code == 200, response.text
    assert materialised == [root["content_version"]]


@pytest.mark.parametrize("rebuilt", ["same_version", "another_version"])
def test_a_live_check_over_a_head_whose_frame_object_is_gone_rebuilds_it_and_answers(
    monkeypatch: pytest.MonkeyPatch, rebuilt: str
) -> None:
    """A live share slot's check of a derived frame (`DatasetsNewestFrames.newest`) runs its
    recipe on a source that settles heads itself. Over a fresh head whose stored frame is
    linked and servable but whose object is gone, read in a sum whose files have aged out, the
    source settles the head once more with that frame known unusable: the head rebuilds,
    storing the frame again, and the check answers a frame. A rebuild naming another version
    answers pending, so the retry reads every root of the dataset at that one version."""
    cell, running = DepsCell(), RunningAnalyses()
    make = definition_tests.make_client
    monkeypatch.setattr(
        definition_tests,
        "make_client",
        lambda **kwargs: make(**kwargs, deps_cell=cell, running_analyses=running),
    )
    client, store, root = _rig()
    spec_root = {"spec_id": root["spec_id"], "rendering": root["rendering"]}
    stored = _post(client, _aggregate(spec_root, group_by=["recipient"]))
    assert stored.status_code == 200, stored.text
    member = stored.json()["ref"]["members"][0]
    frame = FrameRef(spec_id=member["spec"]["spec_id"], content_version=member["content_version"])
    summed = _derived_version(store)["content_version"]
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest IN ("
            "SELECT artifact_digest FROM datasets.version_artifact WHERE content_version = %s)",
            ("2000-01-01T00:00:00+00:00", summed),
        )
    _lose_frame_object(monkeypatch, store, root)
    materialised: list[str] = []
    serve = heads_heads.serve_spec

    def serving(**kwargs: Any) -> Any:
        kwargs["on_materialised"] = materialised.append
        return serve(**kwargs)

    monkeypatch.setattr(heads_heads, "serve_spec", serving)
    monkeypatch.setattr(definition, "serve_spec", serving)
    if rebuilt == "another_version":
        settle = roots_heads.settled_version
        monkeypatch.setattr(
            roots_heads,
            "settled_version",
            lambda *args, **kwargs: settle(*args, **kwargs) and "cv_" + "f" * 32,
        )

    newest = DatasetsNewestFrames(cell, running=running, budget_seconds=30).newest(
        frame, rendering=None
    )

    assert materialised == [root["content_version"]]
    if rebuilt == "same_version":
        assert newest == frame
    else:
        assert isinstance(newest, NewestPending), newest


@pytest.mark.parametrize(
    ("predicate", "summed"),
    [
        pytest.param(
            {"kind": "ordered_threshold", "column": "value", "op": "gt", "value": 750.0},
            False,
            id="value",
        ),
        pytest.param(
            {"kind": "category_match", "column": "status", "values": ["E"]}, False, id="status"
        ),
        pytest.param(
            {"kind": "category_match", "column": "measurementMethod", "values": ["M"]},
            False,
            id="measurement-method",
        ),
        pytest.param(
            {"kind": "category_match", "column": "recipient", "values": ["country/KEN"]},
            True,
            id="a-role",
        ),
    ],
)
def test_a_filter_on_an_observation_column_under_a_sum_reads_the_root_as_stated(
    predicate: dict, summed: bool
) -> None:
    """A predicate on a column each observation holds apart, its value, status or facets,
    keeps other rows before a sum than after it, so the root under it is read as stated. A
    predicate on a role keeps the same rows either way, and the sum stays."""
    root = SpecRoot(spec_id="spec_" + "a" * 32).model_dump()
    tree = _aggregate(
        {"verb": "filter", "arguments": {"predicates": [predicate]}, "inputs": {"data": root}},
        group_by=["recipient"],
    )

    _, (planned,) = plan_roots(
        AnalysisRequest.model_validate({"tree": tree}),
        source=FakeRootSource(frames={}, newest={}),
        bounds=AnalysisBounds(),
    )

    assert (planned.path_words is not None) is summed


@pytest.mark.parametrize(
    ("predicate", "names_stat_var"),
    [
        pytest.param(
            {
                "kind": "category_match",
                "column": "stat_var",
                "values": [f"dcid:{_MEMBER_A}", f"dcid:{_MEMBER_B}"],
            },
            True,
            id="words-name-stat-var",
        ),
        pytest.param(
            {"kind": "ordered_threshold", "column": "value", "op": "gt", "value": 1.0},
            False,
            id="a-value-filter",
        ),
    ],
)
def test_the_summed_read_advice_names_the_cause_that_left_the_root_unsummed(
    predicate: dict, names_stat_var: bool
) -> None:
    """A root left unsummed over two StatVars is told to read them summed. Only a root whose
    steps name `stat_var` is told to stop naming it; any other is given the groupby alone."""
    client, _, root = _rig()
    tree = _aggregate(
        {"verb": "filter", "arguments": {"predicates": [predicate]}, "inputs": {"data": root}},
        group_by=["recipient"],
    )

    response = _post(client, tree)

    assert response.status_code == 422, response.text
    problem = response.json()
    assert problem["code"] == "stat_var_unresolved", problem
    assert problem["fix"].get("groupby") == _SUMMED, problem
    assert ("name no 'stat_var'" in problem["detail"]) is names_stat_var


@pytest.mark.parametrize("route", ["analysis", "anchor"])
def test_a_party_totals_cut_root_names_no_dataset_version_as_its_base(route: str) -> None:
    """A cut that leaves totals out answers a version of its own, and a cut can leave a
    period out, so it stands in for no dataset version: the answer and the anchor list no
    base for it, and a caller matching an anchor of the raw version refuses it."""
    store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=party_totals._graph(),
        sdmx_transport=party_totals._sdmx_transport(),
        version_store=store,
        code_index=party_totals._code_index(),
        coverage=party_totals._coverage_service(),
        head_writer=_FakeHeadStore(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id, sidecar = party_totals._spec_id_and_sidecar()
    raw = party_totals._mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)
    root = {
        "spec_id": spec_id,
        "content_version": raw["content_version"],
        "rendering": {"columns": [], "without_party_totals": True},
    }

    if route == "anchor":
        populations = [{"spec_id": spec_id, "bindings": {}}]
        response = client.post(
            "/api/datasets/analysis/anchor", json={"roots": [root], "populations": populations}
        )
        assert response.status_code == 200, response.text
        (read,) = response.json()["roots"]
        assert read["content_version"] != raw["content_version"]
        assert "base_content_version" not in read
        return
    response = _post(client, _aggregate(root, group_by=["time_period"]))

    assert response.status_code == 200, response.text
    assert response.json()["derived_roots"] == []


def _count_work(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """A counter of the renders of a stored frame, which a root's sum is one of, and of the
    runs that read root frames and evaluate a tree, from the call on."""
    work: Counter[str] = Counter()

    def counted(name: str, call: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            work[name] += 1
            return call(*args, **kwargs)

        return wrapped

    for module, name in (
        (current, "render_stored_rendering"),
        (computing, "evaluated"),
        (runner_answers, "evaluated"),
    ):
        monkeypatch.setattr(module, name, counted(name, getattr(module, name)))
    return work


@pytest.mark.parametrize("kind", ["dataset", "spec"])
@pytest.mark.parametrize(
    "rendering",
    [{"columns": []}, {"columns": [], "without_party_totals": True}, {}],
    ids=["stored_frame", "cut", "default_columns"],
)
def test_a_repeated_request_over_a_summed_root_renders_and_evaluates_nothing(
    monkeypatch: pytest.MonkeyPatch, kind: str, rendering: dict
) -> None:
    """The sum a root is read with is a version of its own, found by its base version and
    minting once a request has rendered it, so the same request again reads its stored
    answer: no sum is rendered, no root frame read and no tree evaluated."""
    client, _, root = _rig()
    root = {**root, "rendering": rendering}
    if kind == "spec":
        root = {key: value for key, value in root.items() if key != "content_version"}
    tree = _aggregate(_filter(root), group_by=["recipient"])
    first = _post(client, tree)
    assert first.status_code == 200, first.text
    assert [summed["count"] for summed in first.json()["stat_vars_summed"]] == [2]
    # A cut can leave a period or an entity out, so a summed root that cuts names no base
    # (conformance C121f).
    assert len(first.json()["derived_roots"]) == (0 if rendering.get("without_party_totals") else 1)

    work = _count_work(monkeypatch)
    again = _post(client, tree)

    assert again.status_code == 200, again.text
    assert again.json() == first.json()
    assert work == Counter()


@pytest.mark.parametrize(
    "rendering",
    [{"columns": []}, {"columns": [], "without_party_totals": True}, {}],
    ids=["stored_frame", "cut", "default_columns"],
)
@pytest.mark.parametrize("summed", [True, False], ids=["summed", "unsummed"])
def test_a_spec_root_keys_as_the_pinned_root_naming_the_version_it_reads(
    monkeypatch: pytest.MonkeyPatch, rendering: dict, summed: bool
) -> None:
    """A Spec root and a dataset root pinned at the version the Spec root reads share one
    request key, in every rendering and summed or not, so the pinned request answers the Spec
    root's stored answer with no render and no evaluation."""
    client, _, root = _rig()
    pinned = {**root, "rendering": rendering}
    spec_root = {"spec_id": root["spec_id"], "rendering": rendering}

    def tree(read: dict) -> dict:
        return _aggregate(read, group_by=["recipient"]) if summed else _filter(read)

    first = _post(client, tree(spec_root))
    assert first.status_code == 200, first.text
    work = _count_work(monkeypatch)
    again = _post(client, tree(pinned))

    assert again.status_code == 200, again.text
    assert again.json() == first.json()
    assert work == Counter()


class _Refusing:
    """A dependency no read may reach: any attribute read is recorded in `reads` and fails."""

    def __init__(self, name: str, reads: list[str]) -> None:
        self._name = name
        self._reads = reads

    def __getattr__(self, attribute: str) -> object:
        self._reads.append(f"{self._name}.{attribute}")
        raise AssertionError(f"keying read {self._name}.{attribute}")


def _refusing_stage(
    monkeypatch: pytest.MonkeyPatch, module: Any, name: str, reads: list[str], **refused: str
) -> list[str]:
    """Run `module.name`, a door stage taking `deps` and `current`, with each dependency
    `refused` names replaced by a `_Refusing` double in both. The list returned names the
    stage once per run."""
    stage = getattr(module, name)
    runs: list[str] = []

    def refusing(*, deps: Any, current: Any = None, **kwargs: Any) -> Any:
        runs.append(name)
        doubles = {field: _Refusing(label, reads) for field, label in refused.items()}
        kwargs["deps"] = replace(deps, **doubles)
        if current is not None:
            kwargs["current"] = replace(current, **doubles)
        return stage(**kwargs)

    monkeypatch.setattr(module, name, refusing)
    return runs


@pytest.mark.parametrize(
    ("kind", "latest", "stale"),
    [
        ("dataset", False, False),
        ("spec", False, False),
        ("spec", False, True),
        ("dataset", True, False),
        ("dataset", True, True),
        ("dataset", "stored", False),
        ("derived", False, False),
    ],
)
@pytest.mark.parametrize("summed", [True, False], ids=["summed", "unsummed"])
def test_keying_reads_no_graph_and_takes_no_reservation_for_any_root(
    monkeypatch: pytest.MonkeyPatch, kind: str, latest: bool | str, stale: bool, summed: bool
) -> None:
    """Keying a request on the key executor, a first request whose sum is not yet recorded and
    a repeat, reads no graph and asks the ledger for nothing, whatever its roots are: a run
    that needs a frame read or render to be keyed is keyed on its analysis thread. A newest
    root whose head is past its recheck window is settled between two keys, in one job on the
    work executor per request, which judges the head against the graph."""
    client, _, root = _rig()
    settles: list[str] = []
    settle_heads = analysis_routes.settle_heads

    def settling(**kwargs: Any) -> dict[str, str]:
        settles.append(threading.current_thread().name)
        return settle_heads(**kwargs)

    monkeypatch.setattr(analysis_routes, "settle_heads", settling)

    def tree(read: dict) -> dict:
        return _aggregate(read, group_by=["recipient"]) if summed else _filter(read)

    if kind == "spec":
        root = {key: value for key, value in root.items() if key != "content_version"}
    if kind == "derived":
        made = _post(client, tree(root))
        assert made.status_code == 200, made.text
        (member,) = made.json()["ref"]["members"]
        root = {"spec_id": member["spec"]["spec_id"], "content_version": member["content_version"]}
    reads: list[str] = []
    runs = _refusing_stage(
        monkeypatch,
        analysis_routes,
        "key_job",
        reads,
        graph="graph",
        materialise_ledger="ledger",
    )

    if stale:
        monkeypatch.setattr(head_freshness, "head_is_fresh", lambda head, *, now, deps: False)

    body = {"tree": tree(root) if kind != "derived" else root, "latest": latest}
    first = client.post("/api/datasets/analysis", json=body)
    again = client.post("/api/datasets/analysis", json=body)

    assert first.status_code == again.status_code == 200, (first.text, again.text)
    assert reads == []
    assert len(runs) >= 2
    if stale:
        assert len(settles) == 2, settles
        # Each settle is followed by a second key over the version it settled.
        assert len(runs) >= 4
    assert all(name.startswith("datasets-work") for name in settles), settles


def test_an_analysis_thread_keying_a_newest_root_reads_no_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Spec root whose sum no record names is keyed on its analysis thread, which reads the
    version keying read for its dataset and never the head store."""
    reads: list[str] = []
    # The door binds its analysis job when the app is built.
    runs = _refusing_stage(
        monkeypatch, analysis_routes, "analysis_job", reads, head_store="head_store"
    )
    client, _, root = _rig()
    spec_root = {"spec_id": root["spec_id"], "rendering": root["rendering"]}

    response = _post(client, _aggregate(spec_root, group_by=["recipient"]))

    assert response.status_code == 200, response.text
    assert reads == []
    assert runs == ["analysis_job"]
    (member,) = response.json()["ref"]["members"]
    (read,) = member["roots"]
    assert read["rendering"]["groupby"] == _SUMMED
    assert response.json()["derived_roots"][0]["base_content_version"] == root["content_version"]


@pytest.mark.parametrize("latest", [False, True], ids=["spec_root", "latest"])
def test_an_anchor_settles_a_stale_head_on_the_work_executor_and_its_thread_reads_no_head(
    monkeypatch: pytest.MonkeyPatch, latest: bool
) -> None:
    """An anchor over a newest root whose head is past its recheck window settles the head as a
    run does: keying reads no graph, one work-executor job settles it, and the anchor's
    analysis thread reads the version settled and never the head store."""
    client, _, root = _rig()
    read = {"spec_id": root["spec_id"], "rendering": root["rendering"]} if not latest else root
    reads: list[str] = []
    keys = _refusing_stage(
        monkeypatch,
        analysis_routes,
        "anchor_key_job",
        reads,
        graph="graph",
        materialise_ledger="ledger",
    )
    anchors = _refusing_stage(
        monkeypatch, analysis_routes, "anchor_job", reads, head_store="head_store"
    )
    settles: list[str] = []
    settle_heads = analysis_routes.settle_heads

    def settling(**kwargs: Any) -> dict[str, str]:
        settles.append(threading.current_thread().name)
        return settle_heads(**kwargs)

    monkeypatch.setattr(analysis_routes, "settle_heads", settling)
    monkeypatch.setattr(head_freshness, "head_is_fresh", lambda head, *, now, deps: False)
    populations = [{"spec_id": root["spec_id"], "bindings": {}}]

    response = client.post(
        "/api/datasets/analysis/anchor",
        json={"roots": [read], "populations": populations, "latest": latest},
    )

    assert response.status_code == 200, response.text
    assert reads == []
    assert keys == ["anchor_key_job", "anchor_key_job"]
    assert anchors == ["anchor_job"]
    assert len(settles) == 1 and settles[0].startswith("datasets-work"), settles
    (version,) = response.json()["roots"]
    assert version["content_version"] == root["content_version"]


@pytest.mark.parametrize("root_kind", ["unknown", "stale"])
def test_an_anchor_over_invalid_populations_refuses_before_reading_a_head(
    monkeypatch: pytest.MonkeyPatch, root_kind: str
) -> None:
    """An anchor whose populations do not parse refuses `op_spec_invalid` before any root is
    resolved: a Spec root no registry holds does not answer `spec_not_found` in its place, and
    a stale head is not settled."""
    client, _, root = _rig()
    spec_id = "spec_" + "f" * 32 if root_kind == "unknown" else root["spec_id"]
    monkeypatch.setattr(head_freshness, "head_is_fresh", lambda head, *, now, deps: False)
    settles: list[str] = []
    monkeypatch.setattr(
        analysis_routes, "settle_heads", lambda **kwargs: settles.append("settle") or {}
    )

    response = client.post(
        "/api/datasets/analysis/anchor",
        json={"roots": [{"spec_id": spec_id}], "populations": [{"bindings": {}}]},
    )

    assert response.status_code == 422, response.text
    assert response.json()["code"] == "op_spec_invalid"
    assert settles == []


@pytest.mark.parametrize("stage", ["second_key", "analysis_thread"])
def test_a_head_no_stage_settled_answers_202_and_logs_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, stage: str
) -> None:
    """A newest root whose head is still unsettled where it is read, as when a registry change
    moves its posted id between stages, answers 202 with no operations and `Retry-After`, and
    logs one line naming the served id and the id it was posted under: after the second key
    when the settle stage settled another definition, and on the analysis thread when keying
    read no version for it."""
    if stage == "analysis_thread":
        # The door binds its analysis job when the app is built.
        job = analysis_routes.analysis_job

        def forgetting(*, keyed: Any, **kwargs: Any) -> Any:
            return job(keyed=replace(keyed, versions={}), **kwargs)

        monkeypatch.setattr(analysis_routes, "analysis_job", forgetting)
    client, _, root = _rig()
    spec_root = {"spec_id": root["spec_id"], "rendering": root["rendering"]}
    if stage == "second_key":
        monkeypatch.setattr(analysis_routes, "settle_heads", lambda **_: {})
        monkeypatch.setattr(roots_heads, "fresh_head_version", lambda *_, **__: None)
    else:
        fresh = roots_heads.fresh_head_version
        monkeypatch.setattr(
            roots_heads,
            "fresh_head_version",
            lambda *args, **kwargs: (
                None
                if threading.current_thread().name.startswith("datasets-analysis_")
                else fresh(*args, **kwargs)
            ),
        )

    with caplog.at_level(logging.WARNING, logger=analysis_door.__name__):
        response = _post(client, _aggregate(spec_root, group_by=["recipient"]))

    assert response.status_code == 202, response.text
    assert response.json()["operations"] == []
    assert response.headers["Retry-After"] == "5"
    (line,) = [
        record
        for record in caplog.records
        if getattr(record, JSON_FIELDS_ATTR, {}).get("event") == "datasets_analysis_heads_unsettled"
    ]
    assert getattr(line, JSON_FIELDS_ATTR)["heads"] == {root["spec_id"]: root["spec_id"]}


def test_a_request_over_three_stale_datasets_settles_them_in_one_job_and_one_202(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three Spec roots of three datasets whose heads are past their recheck window, two of
    them rebuilding past the inline budget: keying names all three, one work-executor job
    settles them, and one 202 names both queued rebuilds."""
    client, _, root = _rig()
    spec_ids = [root["spec_id"]]
    for window in (_ALL_WITH_PARTIAL, {"kind": "range", "start_year": 2010}):
        spec_id, sidecar = _spec_id_and_sidecar(window=window)
        _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)
        spec_ids.append(spec_id)
    first, second, third = (
        {"spec_id": spec_id, "rendering": root["rendering"]} for spec_id in spec_ids
    )
    monkeypatch.setattr(head_freshness, "head_is_fresh", lambda head, *, now, deps: False)
    settle = roots_heads.settle_head
    settles: list[str] = []

    def settling(*, stored: Any, **kwargs: Any) -> str:
        settles.append(stored.spec_id)
        if stored.spec_id == root["spec_id"]:
            return settle(stored=stored, **kwargs)
        operation = _operation(id=f"op_{stored.spec_id[-6:]}", state="pending")
        raise OperationSubmitted(operation=operation)

    jobs: list[str] = []
    settle_heads = analysis_routes.settle_heads

    def job(**kwargs: Any) -> dict[str, str]:
        jobs.append(threading.current_thread().name)
        return settle_heads(**kwargs)

    monkeypatch.setattr(roots_heads, "settle_head", settling)
    monkeypatch.setattr(analysis_routes, "settle_heads", job)
    share = {"verb": "share_of", "arguments": {"on": ["recipient"]}}
    tree = {
        **share,
        "inputs": {
            "data": _filter(first),
            "other": {**share, "inputs": {"data": _filter(second), "other": _filter(third)}},
        },
    }

    response = _post(client, tree)

    assert response.status_code == 202, response.text
    assert sorted(response.json()["operations"]) == sorted(
        f"op_{spec_id[-6:]}" for spec_id in spec_ids[1:]
    )
    assert sorted(settles) == sorted(spec_ids)
    assert len(jobs) == 1
    assert jobs[0].startswith("datasets-work"), jobs


def test_a_request_over_three_stale_datasets_rebuilds_one_inline_and_queues_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three Spec roots of three datasets whose heads are past their recheck window and age,
    each rebuild within the sync budget: the settle stage rebuilds one inline
    (`analysis_settle_inline_rebuilds`) and submits the other two as operations, so the
    request answers 202 naming them."""
    client, _, root = _rig(
        operation_store=lambda store: LiveOperationStore(store=store), task_client=FakeTaskClient()
    )
    spec_ids = [root["spec_id"]]
    for window in (_ALL_WITH_PARTIAL, {"kind": "range", "start_year": 2010}):
        spec_id, sidecar = _spec_id_and_sidecar(window=window)
        _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)
        spec_ids.append(spec_id)
    monkeypatch.setattr(head_freshness, "head_is_fresh", lambda head, *, now, deps: False)
    monkeypatch.setattr(head_freshness, "max_age", lambda head, *, deps: timedelta(0))
    materialised: list[str] = []
    serve = heads_heads.serve_spec

    def serving(**kwargs: Any) -> Any:
        recorded = kwargs.get("on_materialised")

        def on_materialised(version: str) -> None:
            materialised.append(version)
            if recorded is not None:
                recorded(version)

        kwargs["on_materialised"] = on_materialised
        return serve(**kwargs)

    monkeypatch.setattr(heads_heads, "serve_spec", serving)
    monkeypatch.setattr(definition, "serve_spec", serving)
    first, second, third = (
        {"spec_id": spec_id, "rendering": root["rendering"]} for spec_id in spec_ids
    )
    share = {"verb": "share_of", "arguments": {"on": ["recipient"]}}
    tree = {
        **share,
        "inputs": {
            "data": _filter(first),
            "other": {**share, "inputs": {"data": _filter(second), "other": _filter(third)}},
        },
    }

    response = _post(client, tree)

    assert len(materialised) == 1, materialised
    assert response.status_code == 202, response.text
    assert len(response.json()["operations"]) == 2
    assert len(materialised) == 1


@pytest.mark.parametrize("cold", [1, 0], ids=["kept-then-cold", "cold-then-kept"])
def test_a_request_over_a_kept_head_and_a_cold_one_rebuilds_the_cold_one_inline(
    monkeypatch: pytest.MonkeyPatch, cold: int
) -> None:
    """Two Spec roots of two datasets whose heads are past their recheck window, one head kept
    on its matching fingerprint and the other past its age: the settle stage judges both
    first, so the one inline rebuild (`analysis_settle_inline_rebuilds`) goes to the cold
    head wherever the request names it, and the request answers 200."""
    client, _, root = _rig(
        operation_store=lambda store: LiveOperationStore(store=store), task_client=FakeTaskClient()
    )
    spec_id, sidecar = _spec_id_and_sidecar(window=_ALL_WITH_PARTIAL)
    _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)
    spec_ids = [root["spec_id"], spec_id]
    monkeypatch.setattr(head_freshness, "head_is_fresh", lambda head, *, now, deps: False)
    max_age = head_freshness.max_age
    monkeypatch.setattr(
        head_freshness,
        "max_age",
        lambda head, *, deps: (
            timedelta(0) if head.subject_id == spec_ids[cold] else max_age(head, deps=deps)
        ),
    )
    materialised: list[str] = []
    serve = heads_heads.serve_spec

    def serving(**kwargs: Any) -> Any:
        recorded = kwargs["on_materialised"]

        def on_materialised(version: str) -> None:
            materialised.append(kwargs["stored"].spec_id)
            recorded(version)

        return serve(**{**kwargs, "on_materialised": on_materialised})

    monkeypatch.setattr(heads_heads, "serve_spec", serving)
    monkeypatch.setattr(definition, "serve_spec", serving)
    first, second = ({"spec_id": one, "rendering": root["rendering"]} for one in spec_ids)
    tree = {
        "verb": "share_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {"data": _filter(first), "other": _filter(second)},
    }

    response = _post(client, tree)

    assert response.status_code == 200, response.text
    assert materialised == [spec_ids[cold]]


def test_a_settle_past_the_settling_limit_waits_and_refuses_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With one settle job allowed (`analysis_settle_max_concurrency`), a request whose stale
    head would settle while another request's settle holds that place waits for it, and
    refuses retryable 503 once the wait, shortened to a fifth of a second, ends. It never
    reaches the work executor."""
    monkeypatch.setattr(analysis_routes, "SETTLE_WAIT_SECONDS", 0.2)
    client, _, root = _rig(
        settings=settings_with(
            DatasetsBuildSettings.from_env(), update={"analysis_settle_max_concurrency": 1}
        )
    )
    spec_id, sidecar = _spec_id_and_sidecar(window=_ALL_WITH_PARTIAL)
    _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)
    monkeypatch.setattr(head_freshness, "head_is_fresh", lambda head, *, now, deps: False)
    entered, release = threading.Event(), threading.Event()
    settle_heads = analysis_routes.settle_heads
    settled: list[dict[str, str]] = []

    def settling(*, heads: Any, **kwargs: Any) -> dict[str, str]:
        settled.append(dict(heads))
        if root["spec_id"] in heads:
            entered.set()
            assert release.wait(10)
        return settle_heads(heads=heads, **kwargs)

    monkeypatch.setattr(analysis_routes, "settle_heads", settling)
    held: list[Any] = []
    holder = threading.Thread(
        target=lambda: held.append(
            _post(client, _filter({"spec_id": root["spec_id"], "rendering": root["rendering"]}))
        )
    )
    holder.start()
    try:
        assert entered.wait(10)
        refused = _post(client, _filter({"spec_id": spec_id, "rendering": root["rendering"]}))
    finally:
        release.set()
        holder.join(10)

    assert refused.status_code == 503, refused.text
    assert refused.json()["code"] == "service_unavailable"
    assert [list(heads) for heads in settled] == [[root["spec_id"]]]
    assert held[0].status_code == 200, held[0].text


def test_a_settle_whose_request_timed_out_holds_its_place_until_its_job_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With one settle job allowed, a request whose settle job outlives the request's deadline
    answers 504 while the job runs on, and the job keeps the settle place until it ends: a
    second request meanwhile refuses retryable 503 and never reaches the work executor. Once
    the job ends, the place is free again."""
    monkeypatch.setattr(analysis_routes, "SETTLE_WAIT_SECONDS", 0.2)
    client, _, root = _rig(
        settings=settings_with(
            DatasetsBuildSettings.from_env(),
            update={"analysis_settle_max_concurrency": 1, "analysis_timeout_seconds": 0.5},
        )
    )
    spec_id, sidecar = _spec_id_and_sidecar(window=_ALL_WITH_PARTIAL)
    _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)
    monkeypatch.setattr(head_freshness, "head_is_fresh", lambda head, *, now, deps: False)
    release = threading.Event()
    settle_heads = analysis_routes.settle_heads
    settled: list[list[str]] = []

    def settling(*, heads: Any, **kwargs: Any) -> dict[str, str]:
        settled.append(list(heads))
        if root["spec_id"] in heads:
            assert release.wait(10)
        return settle_heads(heads=heads, **kwargs)

    monkeypatch.setattr(analysis_routes, "settle_heads", settling)
    other = _filter({"spec_id": spec_id, "rendering": root["rendering"]})
    try:
        timed_out = _post(
            client, _filter({"spec_id": root["spec_id"], "rendering": root["rendering"]})
        )
        refused = _post(client, other)
    finally:
        release.set()
    # The job's completion gives the place back, on the worker thread, once its settle ends.
    after = _post(client, other)
    for _ in range(50):
        if after.status_code != 503:
            break
        after = _post(client, other)

    assert timed_out.status_code == 504, timed_out.text
    assert refused.status_code == 503, refused.text
    assert refused.json()["code"] == "service_unavailable"
    assert settled[:2] == [[root["spec_id"]], [spec_id]]
    assert after.status_code == 200, after.text


def test_a_repeated_spec_root_request_reads_the_version_a_moved_head_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Spec root's repeat is answered from its stored answer while its head stands. Once the
    head is past its age and the source holds other values, the repeat rebuilds and answers
    the new version's sum."""
    body = {"text": _CSV_BODY}
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            text=body["text"],
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )
    )
    client, _, root = _rig(sdmx_transport=transport)
    tree = _aggregate(
        {"spec_id": root["spec_id"], "rendering": root["rendering"]}, group_by=["recipient"]
    )
    first = _post(client, tree)
    assert first.status_code == 200, first.text
    body["text"] = _CSV_BODY.replace(",2020,1000,", ",2020,600,")

    standing = _post(client, tree)
    monkeypatch.setattr(head_freshness, "head_is_fresh", lambda head, *, now, deps: False)
    monkeypatch.setattr(head_freshness, "max_age", lambda head, *, deps: timedelta(0))
    moved = _post(client, tree)

    assert standing.json() == first.json()
    assert moved.status_code == 200, moved.text
    (before,) = first.json()["derived_roots"]
    (after,) = moved.json()["derived_roots"]
    assert after["base_content_version"] != before["base_content_version"]
    assert moved.json()["frame_content_version"] != first.json()["frame_content_version"]


def _derived_version(store: FakeVersionRecordDatasetStore) -> dict[str, Any]:
    """The one derived version `store` records: its version, base and record row."""
    with store.transaction() as tx:
        (row,) = tx.fetch_all(
            "SELECT * FROM datasets.version_record WHERE base_content_version IS NOT NULL"
        )
    return row


def _revoke(store: FakeVersionRecordDatasetStore, spec_id: str, content_version: str) -> None:
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, %s, %s)",
            (spec_id, content_version, "takedown", "2026-01-01T00:00:00+00:00"),
        )


def _swapping_transport(body: dict[str, str]) -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            text=body["text"],
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )
    )


# The two members' 2020 values swapped: another dataset version whose sum is the same.
_SWAPPED_BODY = (
    _CSV_BODY.replace(",2020,1000,", ",2020,FIRST,")
    .replace(",2020,500,", ",2020,1000,")
    .replace(",2020,FIRST,", ",2020,500,")
)


def test_two_mintings_of_one_dataset_version_each_read_their_own_recorded_sum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two sums of one dataset version, keeping different axes, are two recorded versions. In
    either order, each repeat reads the version its own sum recorded, with no render."""
    client, _, root = _rig(two_axes=True)
    by_recipient = _aggregate(root, group_by=["recipient"])
    by_axis = _aggregate(root, group_by=["recipient", "testAxis"])
    first = {"recipient": _post(client, by_recipient), "axis": _post(client, by_axis)}
    assert first["recipient"].status_code == first["axis"].status_code == 200
    assert (
        first["recipient"].json()["frame_content_version"]
        != (first["axis"].json()["frame_content_version"])
    )

    work = _count_work(monkeypatch)
    repeats = [
        ("axis", _post(client, by_axis)),
        ("recipient", _post(client, by_recipient)),
        ("recipient", _post(client, by_recipient)),
        ("axis", _post(client, by_axis)),
    ]

    for name, repeat in repeats:
        assert repeat.json() == first[name].json(), name
    assert work["render_stored_rendering"] == 0


@pytest.mark.parametrize("moved", ["code_index", "render_format", "sum_rule"])
def test_a_recorded_sum_is_read_again_only_under_the_stamp_it_was_rendered_under(
    monkeypatch: pytest.MonkeyPatch, moved: str
) -> None:
    """A sum's levels, cut and summable axes follow the code index, its cells the render
    format, and its totals the sum rule, so a recorded sum answers a repeat only under the
    stamp of all three it was rendered under (`versions.rendering_stamp`, `versions.link_stamp`):
    under another index, format or rule the root renders once, which records the new stamp, and
    the next repeat renders nothing."""
    index = _hierarchical_code_index()
    client, _, root = _rig(code_index=index)
    tree = _aggregate(_filter(root), group_by=["recipient"])
    first = _post(client, tree)
    assert first.status_code == 200, first.text

    if moved == "code_index":
        monkeypatch.setattr(index, "stamp", replace(index.stamp, content_hash="sha256:another"))
    elif moved == "render_format":
        monkeypatch.setattr(versions_module, "RENDER_FORMAT", "another_format")
    else:
        monkeypatch.setattr(versions_module, "SUM_RULE", "another_rule")
    work = _count_work(monkeypatch)
    moved = _post(client, tree)
    renders_under_another_index = work["render_stored_rendering"]
    work.clear()
    again = _post(client, tree)

    assert moved.status_code == again.status_code == 200, moved.text
    assert again.json()["frame_content_version"] == first.json()["frame_content_version"]
    assert renders_under_another_index == 1
    assert work["render_stored_rendering"] == 0


def test_a_newest_recorded_sum_that_cannot_serve_renders_in_place_of_an_older_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the newest version recorded for a dataset version and minting is read. When its
    stored frame is not servable the root is not keyed from records: it renders, and is keyed
    on the version the render makes, so an older recorded version does not answer in its
    place."""
    newer_cv = "cv_" + "9" * 32
    client, store, root = _rig()
    tree = _aggregate(root, group_by=["recipient"])
    first = _post(client, tree)
    assert first.status_code == 200, first.text
    recorded = _derived_version(store)
    newer = {
        **recorded,
        "content_version": newer_cv,
        "recorded_at": recorded["recorded_at"] + timedelta(seconds=1),
    }
    # The newer version links the sum's file with the same head and index, and no stored frame.
    with store.transaction() as tx:
        rows = {
            table: [
                {**row, "content_version": newer_cv}
                for row in tx.fetch_all(
                    f"SELECT * FROM datasets.{table} WHERE content_version = %s",
                    (recorded["content_version"],),
                )
            ]
            for table in ("version_artifact", "version_artifact_head")
        }
        sums = {
            row["rendering_key"]
            for row in rows["version_artifact"]
            if "groupby" in row["rendering"]
        }
        for table, row in [
            ("version_record", newer),
            *(("version_artifact", row) for row in rows["version_artifact"]),
            *(("version_artifact_head", row) for row in rows["version_artifact_head"]),
        ]:
            if table != "version_record" and row["rendering_key"] not in sums:
                continue
            tx.execute(
                f"INSERT INTO datasets.{table} ({', '.join(row)}) "
                f"VALUES ({', '.join('%s' for _ in row)})",
                tuple(
                    json.dumps(value) if isinstance(value, list) else value
                    for value in row.values()
                ),
            )

    work = _count_work(monkeypatch)
    again = _post(client, tree)

    assert again.status_code == 200, again.text
    assert again.json()["frame_content_version"] == recorded["content_version"]
    assert work["render_stored_rendering"] == 1


_PROBE = {"x-dfo-principal": "probe-secret"}


def _verifying(
    monkeypatch: pytest.MonkeyPatch, *, settings: dict[str, Any] | None = None, **rig: Any
) -> tuple[Any, Any, dict, list[int]]:
    """`_rig` with the `verify` grant and `settings`, and the list each verification's ledger
    reservation is counted in as it is taken."""
    settings = settings_with(
        DatasetsBuildSettings.from_env(),
        update={"verify_principal": "probe-secret", **(settings or {})},
    )
    client, store, root = _rig(settings=settings, **rig)
    taken: list[int] = []
    permit = analysis_door.analysis_permit

    def counted(current: Any, deps: Any) -> Callable[..., Any]:
        inner = permit(current, deps)

        def taking(price: Price) -> Any:
            taken.append(1)
            return inner(price)

        return taking

    monkeypatch.setattr(analysis_door, "analysis_permit", counted)
    monkeypatch.setattr(analysis_routes, "analysis_permit", counted)
    monkeypatch.setattr(verify, "analysis_permit", counted)
    return client, store, root, taken


def _rows(client: Any, root: dict) -> int:
    """The rows the version `root` names records."""
    snapshot = client.get(f"/api/datasets/{root['spec_id']}/{root['content_version']}")
    assert snapshot.status_code == 200, snapshot.text
    return int(snapshot.json()["coverage"]["rows"])


def _verify_capped(
    monkeypatch: pytest.MonkeyPatch, client: Any, tree: dict, *, max_root_rows: int
) -> Any:
    bounds = analysis_door.analysis_bounds
    for module in (analysis_door, analysis_routes, verify):
        monkeypatch.setattr(
            module,
            "analysis_bounds",
            lambda current: replace(bounds(current), max_root_rows=max_root_rows),
        )
    return client.post(
        "/api/datasets/analysis", json={"tree": tree, "verify": True}, headers=_PROBE
    )


@pytest.mark.parametrize("shape", ["render_needed_first", "located_first", "unserved_recorded_sum"])
def test_a_verification_past_the_root_row_bound_refuses_before_its_reservation(
    monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    """A verification whose roots will hold more rows than the bound refuses `over_ceiling`
    from records, taking no ledger reservation and rendering nothing, wherever a root that
    renders in memory sits among them: the rows a summed root renders from count, whether no
    record names its sum or its recorded sum's files have aged out."""
    client, store, root, taken = _verifying(monkeypatch)
    rows = _rows(client, root)
    summed = _aggregate(root, group_by=["recipient"])
    if shape == "unserved_recorded_sum":
        first = _post(client, summed)
        assert first.status_code == 200, first.text
        derived = _derived_version(store)["content_version"]
        with store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest IN ("
                "SELECT artifact_digest FROM datasets.version_artifact WHERE content_version = %s)",
                ("2000-01-01T00:00:00+00:00", derived),
            )
        tree, cap = summed, rows - 1
    else:
        # The root again under a step naming `stat_var`, read unsummed from its stored frame.
        unsummed = _aggregate(root, group_by=["recipient", "stat_var"])
        sides = (summed, unsummed) if shape == "render_needed_first" else (unsummed, summed)
        tree = {
            "verb": "share_of",
            "arguments": {"on": ["recipient"]},
            "inputs": {"data": sides[0], "other": sides[1]},
        }
        cap = 2 * rows - 1
    taken.clear()
    work = _count_work(monkeypatch)

    verified = _verify_capped(monkeypatch, client, tree, max_root_rows=cap)

    assert verified.status_code == 200, verified.text
    body = verified.json()
    assert body["refusal_code"] == "over_ceiling", body
    assert body["refusal_reason"].startswith("analysis_root_rows: ")
    assert taken == []
    assert work["render_stored_rendering"] == 0


@pytest.mark.parametrize("read", ["stat_vars", "sum"])
def test_a_verification_past_the_fold_ceiling_refuses_with_no_outcome(
    monkeypatch: pytest.MonkeyPatch, read: str
) -> None:
    """A verification whose root's sum reads a frame past `groupby_fold_max_rows` refuses
    `over_ceiling` (`rows`) 422 with no outcome, whether the refusal comes as the version's
    StatVars are counted from its frame or as the sum folds it in memory: the ceiling is the
    instance's, derived from its outside class's cap, so the refusal is for capacity and says
    nothing about the computation (`render.FoldPastCeiling`)."""
    if read == "stat_vars":
        _old_trace(monkeypatch)
    client, _, root, _ = _verifying(monkeypatch, settings={"groupby_fold_max_rows": 1})

    verified = client.post(
        "/api/datasets/analysis",
        json={"tree": _aggregate(root, group_by=["recipient"]), "verify": True},
        headers=_PROBE,
    )

    assert verified.status_code == 422, verified.text
    body = verified.json()
    assert (body["code"], body["ceiling_kind"]) == ("over_ceiling", "rows")
    assert "outcome" not in body


@pytest.mark.parametrize("shape", ["sole", "summed"])
def test_a_verification_counts_a_root_planned_under_two_word_sets_once(
    monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    """A root under two sets of path words that imply one rendering is one root of the run,
    so a verification bounds its rows once, as the run reads them, and computes it under a
    bound that holds one copy of its rows: a root of one StatVar read as stated, and a root of
    several whose implied sum no record names, rendered in memory under the reservation."""
    client, _, root, taken = _verifying(monkeypatch, sole=shape == "sole")
    other = root if shape == "sole" else _aggregate(root, group_by=["recipient"])
    tree = {
        "verb": "share_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {
            "data": _aggregate(root, group_by=["recipient", "time_period"]),
            "other": other,
        },
    }

    verified = _verify_capped(monkeypatch, client, tree, max_root_rows=_rows(client, root))

    assert verified.status_code == 200, verified.text
    body = verified.json()
    assert (body["outcome"], body["refusal_code"]) == ("not_stored", None), body
    assert taken == [1]


def test_a_verification_with_an_unavailable_root_reads_a_merged_root_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a root that cannot be read, a root under two sets of path words that imply one
    rendering is still read once, so the reads stay within the bound the records gave and the
    verification names the unavailable root, refusing nothing."""
    client, _, root, _ = _verifying(monkeypatch, sole=True)
    missing = {**root, "content_version": "cv_" + "0" * 32}
    tree = {
        "verb": "share_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {
            "data": {
                "verb": "share_of",
                "arguments": {"on": ["recipient"]},
                "inputs": {
                    "data": _aggregate(root, group_by=["recipient", "time_period"]),
                    "other": root,
                },
            },
            "other": missing,
        },
    }

    verified = _verify_capped(monkeypatch, client, tree, max_root_rows=_rows(client, root))

    assert verified.status_code == 200, verified.text
    body = verified.json()
    assert (body["outcome"], body["refusal_code"]) == ("roots_unavailable", None), body
    assert [unread["content_version"] for unread in body["unavailable_roots"]] == [
        missing["content_version"]
    ]


def _old_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mint traces as a build before traces counted each StatVar's observations did."""
    monkeypatch.setattr(
        ResolvedStatVar,
        "as_trace_entry",
        lambda self: {"ref": self.ref, "roles": list(self.roles)},
    )


@pytest.mark.parametrize("shape", ["two_sums", "two_sums_within_bound", "one_stat_var"])
def test_a_verification_over_an_old_trace_root_under_two_word_sets_counts_what_each_reads(
    monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    """A root of a version whose trace counts no observations, reached under two word sets,
    is bounded by the reads its StatVars decide once its `stat_var` column is read, each under
    a reservation of its own, before the computation's reservation is taken: two sums of it
    count twice and refuse past the bound with nothing rendered and no such reservation, and a
    version of one StatVar, read unsummed under both, counts once. Within the bound, the two
    sums are priced once each, so the verification renders both under its reservation and
    refuses nothing."""
    _old_trace(monkeypatch)
    two_sums = shape.startswith("two_sums")
    client, _, root, taken = _verifying(
        monkeypatch, two_axes=two_sums, sole=shape == "one_stat_var"
    )
    rows = _rows(client, root)
    other = ["recipient", "testAxis"] if two_sums else ["recipient", "time_period"]
    tree = {
        "verb": "share_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {
            "data": _aggregate(root, group_by=["recipient"]),
            "other": _aggregate(root, group_by=other),
        },
    }
    work = _count_work(monkeypatch)

    cap = {"two_sums": 2 * rows - 1, "two_sums_within_bound": 2 * rows}.get(shape, rows)
    verified = _verify_capped(monkeypatch, client, tree, max_root_rows=cap)

    assert verified.status_code == 200, verified.text
    body = verified.json()
    assert work["render_stored_rendering"] == 0
    if shape == "two_sums":
        assert body["refusal_code"] == "over_ceiling", body
        assert body["refusal_reason"].startswith("analysis_root_rows: ")
    else:
        assert (body["outcome"], body["refusal_code"]) == ("not_stored", None), body
    assert taken == ([] if shape == "two_sums" else [1])


def test_a_verification_over_an_old_trace_root_counts_its_recorded_sum_before_its_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root of a version whose trace counts no observations and whose StatVars no read
    recorded, with its implied sum recorded, is bounded before the reservation by the rows of
    that sum, the rows the run reads, so a bound that holds the sum and not the version
    computes the tree as the run does."""
    _old_trace(monkeypatch)
    client, store, root, taken = _verifying(monkeypatch)
    tree = _aggregate(root, group_by=["recipient"])
    assert _post(client, tree).status_code == 200
    derived = _derived_version(store)
    summed = _rows(client, {**root, "content_version": derived["content_version"]})
    assert summed < _rows(client, root)
    with store.transaction() as tx:
        tx.execute("DELETE FROM datasets.version_stat_vars")
    taken.clear()

    verified = _verify_capped(monkeypatch, client, tree, max_root_rows=summed)

    assert verified.status_code == 200, verified.text
    body = verified.json()
    assert body["refusal_code"] is None, body
    assert taken == [1]


def test_a_stated_sum_whose_stored_rendering_counts_what_it_summed_reads_no_stat_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root stated with a groupby needs its version's StatVars only to count what it summed,
    so one served by a stored rendering whose `stat_vars_summed` warning states that count
    reads none: over a version whose trace counts no observations, whose StatVars no read
    recorded and whose stored frame is a frame1 document past the decode bound, it answers
    from its stored sum, and the document is never requested."""
    _old_trace(monkeypatch)
    artifacts: list[Any] = []

    def artifact_store(store: FakeVersionRecordDatasetStore) -> Any:
        artifacts.append(
            _InventoryRecordingArtifactStore(inventory=LiveArtifactInventory(store=store))
        )
        return artifacts[0]

    client, store, root = _rig(artifact_store=artifact_store)
    tree = _filter({**root, "rendering": {"columns": [], "groupby": _SUMMED}})
    first = _post(client, tree)
    assert first.status_code == 200, first.text
    derived = _derived_version(store)["content_version"]
    digest = link_frame1_only(
        store, artifacts[0], subject_id=root["spec_id"], content_version=root["content_version"]
    )
    record_frame1_size(store, digest=digest, size_bytes=FRAME1_PAST_DECODE_CAP)
    summed = {
        "code": "stat_vars_summed",
        "severity": "info",
        "message": "The series sums observations from more than one StatVar.",
        "contributing_member_count": 2,
    }
    with store.transaction() as tx:
        tx.execute("DELETE FROM datasets.version_stat_vars")
        tx.execute(
            "UPDATE datasets.version_record SET warnings = %s WHERE content_version = %s",
            (json.dumps([summed]), derived),
        )
    requested = spy_on_requests(monkeypatch, artifacts[0], digest=digest)

    again = _post(client, tree)

    assert again.status_code == 200, again.text
    assert again.json()["frame_content_version"] == first.json()["frame_content_version"]
    assert requested == []


def _expire_stored_frame(store: FakeVersionRecordDatasetStore, content_version: str) -> None:
    """Age the stored frame of `content_version` past working retention, its other files
    kept."""
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest IN ("
            "SELECT artifact_digest FROM datasets.version_artifact WHERE content_version = %s "
            'AND rendering LIKE \'%"format": "frame"%\')',
            ("2000-01-01T00:00:00+00:00", content_version),
        )


def test_a_verification_over_a_recorded_refused_sum_reads_the_root_as_the_run_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root whose implied sum the door refused on an earlier read, recorded on its version's
    records, is read unsummed by a verification as by the run, so a stored frame past
    retention under a file still served leaves the root readable to both."""
    client, store, root, _ = _verifying(monkeypatch, code_index=_code_index_no_summable_axis())
    root = {**root, "rendering": {"columns": ["recipient_type"]}}
    tree = _aggregate(root, group_by=["recipient"])
    first = _post(client, tree)
    assert first.status_code == 422, first.text
    _expire_stored_frame(store, root["content_version"])

    ran = _post(client, tree)
    verified = client.post(
        "/api/datasets/analysis", json={"tree": tree, "verify": True}, headers=_PROBE
    )

    assert ran.status_code == 422, ran.text
    assert verified.status_code == 200, verified.text
    body = verified.json()
    assert body["outcome"] != "roots_unavailable", body
    assert body["refusal_code"] == ran.json()["code"]


def test_a_root_revoked_between_staging_and_its_read_is_named_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root whose version is taken down after the verification staged it from records, and
    before its rendering is made under the reservation, is named in `unavailable_roots` as one
    revoked while staging is."""
    client, store, root, _ = _verifying(monkeypatch)
    root = {**root, "rendering": {"columns": ["recipient_type"]}}
    permit = analysis_door.analysis_permit

    def revoking(current: Any, deps: Any) -> Callable[..., Any]:
        inner = permit(current, deps)

        def taking(price: Price) -> Any:
            _revoke(store, root["spec_id"], root["content_version"])
            return inner(price)

        return taking

    monkeypatch.setattr(analysis_door, "analysis_permit", revoking)
    monkeypatch.setattr(analysis_routes, "analysis_permit", revoking)
    monkeypatch.setattr(verify, "analysis_permit", revoking)

    verified = client.post(
        "/api/datasets/analysis", json={"tree": _filter(root), "verify": True}, headers=_PROBE
    )

    assert verified.status_code == 200, verified.text
    body = verified.json()
    assert body["outcome"] == "roots_unavailable", body
    assert [
        (unread["content_version"], unread["code"]) for unread in body["unavailable_roots"]
    ] == [(root["content_version"], "snapshot_revoked")]


def test_a_root_read_from_a_file_and_revoked_as_it_is_read_is_named_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root read from its stored file whose version is taken down once the verification's
    reservation is taken, after it was located from records, makes the verification
    `roots_unavailable`, the computed facts dropped, since the verdict would report data the
    root no longer serves."""
    client, store, root, _ = _verifying(monkeypatch)
    permit = analysis_door.analysis_permit
    work = _count_work(monkeypatch)

    def revoking(current: Any, deps: Any) -> Callable[..., Any]:
        inner = permit(current, deps)

        def taking(price: Price) -> Any:
            _revoke(store, root["spec_id"], root["content_version"])
            return inner(price)

        return taking

    monkeypatch.setattr(analysis_door, "analysis_permit", revoking)
    monkeypatch.setattr(analysis_routes, "analysis_permit", revoking)
    monkeypatch.setattr(verify, "analysis_permit", revoking)

    verified = client.post(
        "/api/datasets/analysis", json={"tree": _filter(root), "verify": True}, headers=_PROBE
    )

    assert verified.status_code == 200, verified.text
    body = verified.json()
    assert work["render_stored_rendering"] == 0
    assert body["outcome"] == "roots_unavailable", body
    assert body["frame_content_version"] is None
    assert [
        (unread["content_version"], unread["code"]) for unread in body["unavailable_roots"]
    ] == [(root["content_version"], "snapshot_revoked")]


def _two_renderings_root(tree: dict) -> dict:
    """The version root `_two_renderings`' tree reads twice."""
    root = tree["inputs"]["other"]["inputs"]["data"]
    return {"spec_id": root["spec_id"], "content_version": root["content_version"]}


def _two_renderings(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, dict, list[tuple[int, int]]]:
    """A verifying client, a tree over two roots each rendered in memory from one stored frame
    (a rendering naming a column, and an implied sum no record names), and the ledger's flat
    charge beside the bytes each verification reservation asks for, as it is taken."""
    client, _, root, _ = _verifying(monkeypatch)
    asked: list[tuple[int, int]] = []
    permit = analysis_door.analysis_permit

    def asking(current: Any, deps: Any) -> Callable[..., Any]:
        inner = permit(current, deps)
        held = current.materialise_ledger

        def taking(price: Price) -> Any:
            asked.append((held.flat_charge, price.bytes))
            return inner(price)

        return taking

    monkeypatch.setattr(analysis_door, "analysis_permit", asking)
    monkeypatch.setattr(analysis_routes, "analysis_permit", asking)
    monkeypatch.setattr(verify, "analysis_permit", asking)
    tree = {
        "verb": "share_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {
            "data": _filter({**root, "rendering": {"columns": ["recipient_type"]}}),
            "other": _aggregate(root, group_by=["recipient"]),
        },
    }
    return client, tree, asked


def _priced(monkeypatch: pytest.MonkeyPatch, price: Callable[[Any, Any], int]) -> dict[str, int]:
    """Each in-memory rendering's plan priced at `price(deps, planned)` bytes, keyed by its
    options."""
    charges: dict[str, int] = {}
    plan = analysis_roots.plan_unstored

    def priced(**kwargs: Any) -> Any:
        planned = plan(**kwargs)
        if planned is None:
            return None
        planned = replace(planned, charge=Price(price(kwargs["deps"], planned), PriceKind.render))
        charges[planned.options.model_dump_json()] = planned.charge.bytes
        return planned

    monkeypatch.setattr(analysis_roots, "plan_unstored", priced)
    return charges


def test_a_verification_over_two_unstored_roots_reserves_their_summed_charge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A verification whose roots render in memory reserves a run's price over them
    (`pricing.analysis`): its base, each rendering's own charge (`current.plan_unstored`),
    since every root is alive while the tree computes, and the engine's share of their rows."""
    client, tree, asked = _two_renderings(monkeypatch)
    charges = _priced(monkeypatch, lambda deps, planned: planned.charge.bytes)

    verified = client.post(
        "/api/datasets/analysis", json={"tree": tree, "verify": True}, headers=_PROBE
    )

    assert verified.status_code == 200, verified.text
    assert verified.json()["refusal_code"] is None, verified.json()
    assert len(charges) == 2, charges
    assert all(charge > 0 for charge in charges.values()), charges
    ((_flat, ask),) = asked
    rows = _rows(client, _two_renderings_root(tree))
    steps = [pricing.Step(Verb.SHARE_OF), pricing.Step(Verb.FILTER), pricing.Step(Verb.AGGREGATE)]
    assert ask == pricing.analysis_bytes(
        roots=[pricing.RootRead(rows=rows, held=charge) for charge in charges.values()],
        steps=steps,
        max_join_rows=DatasetsBuildSettings.from_env().analysis_max_join_rows,
    )


def test_an_in_memory_rendering_is_priced_with_no_facts_fold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An in-memory rendering (`current.plan_unstored`) is stored nowhere, so its price holds no
    move facts' summed read: a bare frame-layout Parquet file of the root's two StatVars with no
    groupby, whose stored render prices that fold in (`StoredRenderPlan.facts_fold`), is priced
    as its render alone, so a verification's total holds no facts' fold. Its render
    (`current.render_unstored`) builds no move facts tap, so it reads no facts."""
    client, _, root, _ = _verifying(monkeypatch)
    captured: list[Any] = []
    definition_deps = analysis_routes.definition_deps

    def capturing(*args: Any, **kwargs: Any) -> Any:
        captured.append(definition_deps(*args, **kwargs))
        return captured[-1]

    monkeypatch.setattr(analysis_routes, "definition_deps", capturing)
    assert _post(client, _aggregate(root, group_by=["recipient"])).status_code == 200
    deps = captured[-1]
    spec_id, content_version = root["spec_id"], root["content_version"]
    stored = deps.snapshot_reader.read_version(spec_id, content_version)
    assert stored is not None
    manifest = stored_manifest(stored)
    bare = MintOptions.model_validate(_BARE)

    planned = current.plan_unstored(
        subject_id=spec_id,
        content_version=content_version,
        options=bare,
        manifest=manifest,
        deps=deps,
    )

    assert planned is not None
    stored_plan = stored_reads.plan_stored_render(
        manifest,
        options=planned.options,
        subject_id=spec_id,
        content_version=content_version,
        read_version=lambda: stored,
        read_locations=lambda: [planned.location],
        deps=deps,
    )
    assert stored_plan.facts_fold
    alone = pricing.render(
        planned.location,
        rows=manifest.coverage.rows,
        folds=False,
        fold_max_rows=deps.settings.groupby_fold_max_rows,
        ledger=deps.materialise_ledger,
    )
    assert (planned.charge.bytes, planned.plan.facts_fold, planned.plan.sums_facts) == (
        alone.bytes,
        False,
        False,
    )
    taps: list[object] = []
    move_facts_tap = render_and_store.move_facts_tap

    def tapping(**kwargs: Any) -> Any:
        taps.append(kwargs["options"])
        return move_facts_tap(**kwargs)

    monkeypatch.setattr(render_and_store, "move_facts_tap", tapping)
    with bounded_materialise_slot(deps.materialise_ledger, charge=planned.charge, wait_seconds=0):
        rendered = current.render_unstored(
            subject_id=spec_id,
            content_version=content_version,
            planned=planned,
            manifest=manifest,
            deps=deps,
            coverage_snapshot=deps.coverage.snapshot(),
        )
    assert rendered is not None
    assert taps == []


def test_a_verification_whose_renderings_pass_the_cap_refuses_before_any_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two renderings each within the outside cap, whose charges with the run's base pass it,
    refuse the verification 422 `over_ceiling` (`bytes`) from records, with no outcome, since
    a capacity refusal says nothing about the computation: no reservation is taken and no
    frame is read."""
    client, tree, asked = _two_renderings(monkeypatch)
    _priced(
        monkeypatch,
        lambda deps, planned: deps.materialise_ledger.cap(ledger.CallerClass.outside) // 2,
    )
    reads: list[int] = []
    for module in (analysis_roots, stored_reads):

        def reading(*args: Any, read: Any = module.read_stored_frame, **kwargs: Any) -> Any:
            reads.append(1)
            return read(*args, **kwargs)

        monkeypatch.setattr(module, "read_stored_frame", reading)

    verified = client.post(
        "/api/datasets/analysis", json={"tree": tree, "verify": True}, headers=_PROBE
    )

    assert verified.status_code == 422, verified.text
    body = verified.json()
    assert (body["code"], body["ceiling_kind"]) == ("over_ceiling", "bytes"), body
    assert "outcome" not in body
    assert reads == []
    assert asked == []


@pytest.mark.parametrize("expired", ["file", "every_file"], ids=["its_file", "its_frame_too"])
def test_a_recorded_sum_whose_files_expired_is_rendered_again(
    monkeypatch: pytest.MonkeyPatch, expired: str
) -> None:
    """A recorded sum past its working tier, its dataset version still servable, is not read:
    the root renders. With only its file expired the render links a new one. With its stored
    frame expired too, the render makes the same version and stores its frame again, which
    renews the frame's location (`<digest>#r<n>`), so the answer stands either way."""
    client, store, root = _rig()
    tree = _aggregate(root, group_by=["recipient"])
    first = _post(client, tree)
    assert first.status_code == 200, first.text
    derived = _derived_version(store)["content_version"]
    frame_kept = 'AND rendering NOT LIKE \'%"format": "frame"%\'' if expired == "file" else ""
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest IN ("
            "SELECT artifact_digest FROM datasets.version_artifact WHERE content_version = %s "
            f"AND rendering LIKE '%groupby%' {frame_kept})"
            if expired == "file"
            else "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest IN ("
            "SELECT artifact_digest FROM datasets.version_artifact WHERE content_version = %s)",
            ("2000-01-01T00:00:00+00:00", derived),
        )

    work = _count_work(monkeypatch)
    again = _post(client, tree)

    assert again.status_code == 200, again.text
    assert again.json() == first.json()
    assert work["render_stored_rendering"] == 1
    if expired == "every_file":
        with store.transaction() as tx:
            renewals = {
                row["renewal"]
                for row in tx.fetch_all(
                    "SELECT renewal FROM datasets.artifact_location WHERE artifact_digest IN ("
                    "SELECT artifact_digest FROM datasets.version_artifact "
                    'WHERE content_version = %s AND rendering LIKE \'%"format": "frame"%\')',
                    (derived,),
                )
            }
        assert renewals == {1}


def test_a_revoked_recorded_sum_is_passed_over_and_the_root_renders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A revoked recorded sum, its dataset version not revoked, is passed over and the root
    renders it from the dataset version's stored frame (conformance C121a). The render makes
    the same version, so the answer stands: revoking the dataset version withdraws it."""
    client, store, root = _rig()
    tree = _aggregate(root, group_by=["recipient"])
    first = _post(client, tree)
    assert first.status_code == 200, first.text
    _revoke(store, root["spec_id"], _derived_version(store)["content_version"])

    work = _count_work(monkeypatch)
    again = _post(client, tree)

    assert again.status_code == 200, again.text
    assert again.json() == first.json()
    assert work["render_stored_rendering"] == 1


def _moved_head_of_the_same_sum(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, FakeVersionRecordDatasetStore, dict, str, str]:
    """A Spec root's client after its head moved to a version whose sum is the first head's:
    the render from the new head links its file under the version the first head recorded,
    whose record keeps the first base. Returns the client, its store, the Spec root, that
    recorded version and the new head."""
    body = {"text": _CSV_BODY}
    client, store, root = _rig(sdmx_transport=_swapping_transport(body))
    spec_root = {"spec_id": root["spec_id"], "rendering": root["rendering"]}
    first = _post(client, _aggregate(spec_root, group_by=["recipient"]))
    assert first.status_code == 200, first.text
    body["text"] = _SWAPPED_BODY
    with monkeypatch.context() as stale:
        stale.setattr(head_freshness, "head_is_fresh", lambda head, *, now, deps: False)
        stale.setattr(head_freshness, "max_age", lambda head, *, deps: timedelta(0))
        moved = _post(client, _aggregate(spec_root, group_by=["recipient"]))
    assert moved.status_code == 200, moved.text
    recorded = _derived_version(store)
    assert moved.json()["frame_content_version"] == recorded["content_version"]
    assert recorded["base_content_version"] == root["content_version"]
    with store.transaction() as tx:
        (new_head,) = {
            row["head_content_version"]
            for row in tx.fetch_all(
                "SELECT head_content_version FROM datasets.version_artifact_head "
                "WHERE head_content_version != %s",
                (root["content_version"],),
            )
        }
    return client, store, spec_root, recorded["content_version"], new_head


def test_a_repeated_request_over_a_moved_head_of_the_same_sum_names_the_new_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored answer is keyed on the dataset version each root was read from, so the same
    tree over a moved head whose sum is unchanged names the new head as its base, and its
    repeat reads that answer with no render and no evaluation."""
    client, _, spec_root, recorded, new_head = _moved_head_of_the_same_sum(monkeypatch)

    work = _count_work(monkeypatch)
    again = _post(client, _aggregate(spec_root, group_by=["recipient"]))

    assert again.status_code == 200, again.text
    assert work == Counter()
    (read,) = again.json()["derived_roots"]
    assert (read["content_version"], read["base_content_version"]) == (recorded, new_head)


@pytest.mark.parametrize("tree", ["filtered", "repeated"])
def test_a_spec_root_read_from_a_recorded_sum_names_the_head_it_was_read_through(
    monkeypatch: pytest.MonkeyPatch, tree: str
) -> None:
    """A Spec root read from a recorded version through a head other than the base its record
    keeps names that head as the dataset version it sums. The tree the first head answered,
    repeated, answers under another key, since the key holds each root's base version, so no
    stored body names the first head."""
    client, _, spec_root, recorded, new_head = _moved_head_of_the_same_sum(monkeypatch)
    data = _filter(spec_root) if tree == "filtered" else spec_root

    standing = _post(client, _aggregate(data, group_by=["recipient"]))

    assert standing.status_code == 200, standing.text
    assert standing.json()["frame_content_version"] == recorded
    (read,) = standing.json()["derived_roots"]
    assert read["base_content_version"] == new_head


def test_a_head_that_moves_between_two_roots_of_one_derived_version_keeps_the_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two roots of one Spec that both read one recorded sum, the head moving after the
    request first reads it to another dataset version of the same sum: the request reads the
    head once, so both roots are read from the version that read names and both name it as
    their base."""
    heads: list[tuple[Any, Any]] = []
    read_head = _FakeHeadStore.read_head

    def recorded(store: Any, subject_id: str) -> Any:
        head = read_head(store, subject_id)
        heads.append((store, head))
        return head

    monkeypatch.setattr(_FakeHeadStore, "read_head", recorded)
    client, _, spec_root, _, new_head = _moved_head_of_the_same_sum(monkeypatch)
    store = heads[-1][0]
    moved = store._heads[spec_root["spec_id"]]
    assert moved.content_version == new_head
    first = next(head for _, head in heads if head is not None and head.content_version != new_head)
    store._heads[spec_root["spec_id"]] = first
    fresh = roots_heads.fresh_head_version
    reads: list[str | None] = []

    def moving(*args: Any, **kwargs: Any) -> str | None:
        reads.append(fresh(*args, **kwargs))
        store._heads[spec_root["spec_id"]] = moved
        return reads[-1]

    monkeypatch.setattr(roots_heads, "fresh_head_version", moving)
    tree = {
        "verb": "share_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {
            "data": _aggregate(spec_root, group_by=["recipient"]),
            # Another rendering, so the two roots stay two, of the same derived version.
            "other": _aggregate({**spec_root, "rendering": {}}, group_by=["recipient"]),
        },
    }

    response = _post(client, tree)

    assert response.status_code == 200, response.text
    assert reads == [first.content_version]
    derived = response.json()["derived_roots"]
    assert {one["base_content_version"] for one in derived} == {first.content_version}


def test_a_recorded_sum_is_not_read_through_a_revoked_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recorded version whose record names another base is not read through a revoked head:
    a root stating the sum refuses `snapshot_revoked` as a render from that head does."""
    client, store, spec_root, _, new_head = _moved_head_of_the_same_sum(monkeypatch)
    _revoke(store, spec_root["spec_id"], new_head)
    # A stated sum, so the root names the summed rendering whatever the head's trace implies.
    stated = {**spec_root, "rendering": {**spec_root["rendering"], "groupby": _SUMMED}}

    revoked = _post(client, _aggregate(stated, group_by=["recipient"]))

    assert revoked.status_code == 410, revoked.text
    assert revoked.json()["code"] == "snapshot_revoked"


def test_a_repeated_request_reads_its_recorded_sum_in_one_store_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lookup reads the recorded version, its revocation and its locations in one read
    (`read_version_state`), and no second read of its locations alone."""
    client, store, root = _rig()
    tree = _aggregate(root, group_by=["recipient"])
    assert _post(client, tree).status_code == 200
    derived = _derived_version(store)["content_version"]
    reads: Counter[str] = Counter()

    def counted(name: str) -> Callable[..., Any]:
        call = getattr(LiveSnapshotReader, name)

        def wrapped(reader: Any, subject_id: str, content_version: str, **kwargs: Any) -> Any:
            if content_version == derived:
                reads[name] += 1
            return call(reader, subject_id, content_version, **kwargs)

        return wrapped

    for name in ("read_artifact_locations", "read_version_state"):
        monkeypatch.setattr(LiveSnapshotReader, name, counted(name))
    again = _post(client, tree)

    assert again.status_code == 200, again.text
    assert reads == Counter({"read_version_state": 1})


@pytest.mark.parametrize(
    "stamped",
    [versions_module, version_store_module],
    ids=["recorded-sum-stamp", "frame-file-key"],
)
def test_a_sum_recorded_under_an_earlier_render_format_renders_once_with_code_cells(
    monkeypatch: pytest.MonkeyPatch, stamped: Any
) -> None:
    """A sum recorded while `stat_var_<axis>` cells held labels, under an earlier answer format
    and an earlier render format in its head rows' stamp (`versions.rendering_stamp`) or in its
    frame-layout file's link key (`version_store.rendering_key`), is not read again: either
    alone makes the root render once, the answer is the one a current build gives, and the next
    repeat renders nothing."""

    def posted(client: Any, root: dict) -> Any:
        return _post(client, _aggregate(_filter(root), group_by=["recipient", "testAxis"]))

    control_client, _, control_root = _rig()
    control = posted(control_client, control_root)
    assert control.status_code == 200, control.text

    client, store, root = _rig()
    with monkeypatch.context() as earlier:
        build = render_module.build_decode_plan

        def label_cells(table: Any, *, index: CodeIndex, extra_refs: Any = ()) -> Any:
            plan = build(table, index=index, extra_refs=extra_refs)
            if plan is None:
                return None
            return replace(
                plan,
                lookup={
                    ref: {
                        system: (code.label if (code := index.code_by_dcid(cell)) else cell)
                        for system, cell in cells.items()
                    }
                    for ref, cells in plan.lookup.items()
                },
            )

        earlier.setattr(render_module, "build_decode_plan", label_cells)
        earlier.setattr(streaming, "build_decode_plan", label_cells)
        earlier.setattr(stamped, "RENDER_FORMAT", "axis_label")
        earlier.setattr(computing, "ANSWER_FORMAT", "analysis_answer/3")
        earlier.setattr(runner_answers, "ANSWER_FORMAT", "analysis_answer/3")
        old = posted(client, root)
    assert old.status_code == 200, old.text
    assert old.json()["frame_content_version"] != control.json()["frame_content_version"]

    work = _count_work(monkeypatch)
    renewed = posted(client, root)
    renders = work["render_stored_rendering"]
    work.clear()
    again = posted(client, root)

    assert renewed.status_code == again.status_code == 200, renewed.text
    assert renders == 1
    assert renewed.json()["frame_content_version"] == control.json()["frame_content_version"]
    assert again.json() == renewed.json()
    assert work == Counter()
    with store.transaction() as tx:
        derived = tx.fetch_all(
            "SELECT content_version FROM datasets.version_record "
            "WHERE base_content_version IS NOT NULL"
        )
    assert len(derived) == 2


def test_an_aged_out_sum_of_an_earlier_render_format_renders_again_under_latest_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `latest: "stored"` a recorded sum whose frame-layout file an earlier render
    format linked, every file of it past retention, is rendered again in the serving format,
    so the answer is the one a current build gives."""

    def posted(client: Any, root: dict) -> Any:
        return client.post(
            "/api/datasets/analysis",
            json={
                "tree": _aggregate(_filter(root), group_by=["recipient", "testAxis"]),
                "latest": "stored",
            },
        )

    control_client, _, control_root = _rig()
    control = posted(control_client, control_root)
    assert control.status_code == 200, control.text

    client, store, root = _rig()
    with monkeypatch.context() as earlier:
        build = render_module.build_decode_plan

        def label_cells(table: Any, *, index: CodeIndex, extra_refs: Any = ()) -> Any:
            plan = build(table, index=index, extra_refs=extra_refs)
            if plan is None:
                return None
            return replace(
                plan,
                lookup={
                    ref: {
                        system: (code.label if (code := index.code_by_dcid(cell)) else cell)
                        for system, cell in cells.items()
                    }
                    for ref, cells in plan.lookup.items()
                },
            )

        earlier.setattr(render_module, "build_decode_plan", label_cells)
        earlier.setattr(streaming, "build_decode_plan", label_cells)
        earlier.setattr(version_store_module, "RENDER_FORMAT", "axis_label")
        earlier.setattr(computing, "ANSWER_FORMAT", "analysis_answer/3")
        earlier.setattr(runner_answers, "ANSWER_FORMAT", "analysis_answer/3")
        old = posted(client, root)
    assert old.status_code == 200, old.text
    derived = _derived_version(store)["content_version"]
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest IN ("
            "SELECT artifact_digest FROM datasets.version_artifact WHERE content_version = %s)",
            ("2000-01-01T00:00:00+00:00", derived),
        )

    renewed = posted(client, root)

    assert renewed.status_code == 200, renewed.text
    assert renewed.json()["frame_content_version"] == control.json()["frame_content_version"]


def test_a_root_whose_render_names_another_frame_answers_202_and_its_retry_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `latest: "stored"` a recorded sum of an earlier render format that the file keys
    do not reveal, as one written under an earlier format and an older enrichment digest, is
    keyed from records and renders another frame when it is located. The render records the
    version it made, so the request answers 202 with no operation and a short `Retry-After`,
    and its retry answers what a current build gives."""

    def posted(client: Any, root: dict) -> Any:
        return client.post(
            "/api/datasets/analysis",
            json={
                "tree": _aggregate(_filter(root), group_by=["recipient", "testAxis"]),
                "latest": "stored",
            },
        )

    control_client, _, control_root = _rig()
    control = posted(control_client, control_root)
    assert control.status_code == 200, control.text

    client, store, root = _rig()
    with monkeypatch.context() as earlier:
        build = render_module.build_decode_plan

        def label_cells(table: Any, *, index: CodeIndex, extra_refs: Any = ()) -> Any:
            plan = build(table, index=index, extra_refs=extra_refs)
            if plan is None:
                return None
            return replace(
                plan,
                lookup={
                    ref: {
                        system: (code.label if (code := index.code_by_dcid(cell)) else cell)
                        for system, cell in cells.items()
                    }
                    for ref, cells in plan.lookup.items()
                },
            )

        earlier.setattr(render_module, "build_decode_plan", label_cells)
        earlier.setattr(streaming, "build_decode_plan", label_cells)
        earlier.setattr(version_store_module, "RENDER_FORMAT", "axis_label")
        earlier.setattr(computing, "ANSWER_FORMAT", "analysis_answer/3")
        earlier.setattr(runner_answers, "ANSWER_FORMAT", "analysis_answer/3")
        old = posted(client, root)
    assert old.status_code == 200, old.text
    derived = _derived_version(store)["content_version"]
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest IN ("
            "SELECT artifact_digest FROM datasets.version_artifact WHERE content_version = %s)",
            ("2000-01-01T00:00:00+00:00", derived),
        )
    monkeypatch.setattr(roots_recorded, "EARLIER_RENDER_FORMATS", ())

    waiting = posted(client, root)
    retried = posted(client, root)

    assert waiting.status_code == 202, waiting.text
    assert waiting.json()["operations"] == []
    assert waiting.headers["Retry-After"] == "1"
    assert retried.status_code == 200, retried.text
    assert retried.json()["frame_content_version"] == control.json()["frame_content_version"]


def test_every_render_format_before_the_serving_one_is_entered_as_earlier() -> None:
    """Each value `RENDER_FORMAT` held is entered in `EARLIER_RENDER_FORMATS` once it changes,
    so a file of that format is still known as one: changing the format fails this until the
    old value is entered and this list extended."""
    assert (*versions_module.EARLIER_RENDER_FORMATS, versions_module.RENDER_FORMAT) == (
        None,
        "axis_label",
        "axis_dcid",
        "axis_dcid_party_kind",
        "axis_dcid_party_kind_series_filer",
    )


def test_every_render_format_a_recipe_root_can_name_is_known() -> None:
    """A stored recipe's root names the format of the file it read, from `axis_dcid` on, so
    `KNOWN_RENDER_FORMATS` holds `RENDER_FORMAT` and every earlier format since then, newest
    first: a format left out reports every recipe recorded under it unreadable."""
    earlier = versions_module.EARLIER_RENDER_FORMATS
    since_recipes = earlier[earlier.index("axis_dcid") :]
    assert (
        versions_module.RENDER_FORMAT,
        *reversed(since_recipes),
    ) == versions_module.KNOWN_RENDER_FORMATS


def _implied(root: dict) -> dict:
    return _aggregate(root, group_by=["recipient"])


def _stated(root: dict) -> dict:
    return _aggregate(
        {**root, "rendering": {"columns": [], "groupby": _SUMMED}}, group_by=["recipient"]
    )


def _two_word_sets(root: dict) -> dict:
    return {
        "verb": "share_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {
            "data": _aggregate(root, group_by=["recipient", "time_period"]),
            "other": _aggregate(root, group_by=["recipient"]),
        },
    }


_ROOT_SHAPES: dict[str, tuple[dict[str, Any], Callable[[dict], dict], str]] = {
    "pinned": ({}, _filter, "pinned"),
    "columns": (
        {},
        lambda root: _filter({**root, "rendering": {"columns": ["recipient_type"]}}),
        "pinned",
    ),
    "stated_sum": ({}, _stated, "pinned"),
    "implied_sum": ({}, _implied, "pinned"),
    "cut_sum": (
        {},
        lambda root: _implied({**root, "rendering": {"columns": [], "without_party_totals": True}}),
        "pinned",
    ),
    "refused_sum": ({"code_index": _code_index_no_summable_axis()}, _implied, "pinned"),
    "refused_sum_unrecorded": (
        {"code_index": _code_index_no_summable_axis()},
        _implied,
        "unrecorded",
    ),
    "old_trace": ({}, _implied, "old_trace"),
    "old_trace_stated_sum": ({}, _stated, "old_trace"),
    "old_trace_one_stat_var_two_word_sets": ({"sole": True}, _two_word_sets, "old_trace"),
    "stored_head": ({}, _implied, "stored"),
}


@pytest.mark.parametrize("shape", list(_ROOT_SHAPES))
def test_the_run_the_next_key_and_a_verification_read_each_root_alike(
    monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    """A request run on its analysis thread, the same request keyed again from what that run
    recorded, and a verification of it resolve every root to the same record, so a stored
    answer is the run's and a verification recomputes the run's roots. A sum whose refusal
    cannot be recorded is folded again on each request and still ends unsummed."""
    rig, tree_of, kind = _ROOT_SHAPES[shape]
    if kind == "old_trace":
        _old_trace(monkeypatch)
    if kind == "unrecorded":

        def unrecordable(*_: object, **__: object) -> None:
            raise store_errors.DatasetsStoreUnavailable("insert failed")

        monkeypatch.setattr(LiveVersionLister, "record_sum_refused", unrecordable)
    client, _, root, _ = _verifying(monkeypatch, **rig)
    tree = tree_of(root)
    body: dict[str, Any] = {"tree": tree}
    if kind == "stored":
        body["latest"] = "stored"
    keyed: list[tuple[str, list[bytes]]] = []
    request_key = runner_answers.request_key

    def keying(working: Any, resolved: Any, **kwargs: Any) -> str:
        key = request_key(working, resolved, **kwargs)
        keyed.append(
            (key, sorted(json.dumps(root.record, sort_keys=True).encode() for root in resolved))
        )
        return key

    monkeypatch.setattr(runner_answers, "request_key", keying)
    computed: list[list[bytes]] = []
    evaluated = computing.evaluated_frames

    def evaluating(working: Any, roots: Any, *args: Any, **kwargs: Any) -> Any:
        computed.append(sorted(json.dumps(root.record, sort_keys=True).encode() for root in roots))
        return evaluated(working, roots, *args, **kwargs)

    monkeypatch.setattr(computing, "evaluated_frames", evaluating)
    monkeypatch.setattr(verification, "evaluated_frames", evaluating)

    ran = client.post("/api/datasets/analysis", json=body)
    run = keyed[-1]
    again = client.post("/api/datasets/analysis", json=body)

    assert ran.status_code == again.status_code, (ran.text, again.text)
    assert ran.status_code in (200, 422), ran.text
    assert keyed[-1] == run
    if kind == "stored":
        return
    computed.clear()
    verified = client.post(
        "/api/datasets/analysis", json={"tree": tree, "verify": True}, headers=_PROBE
    )
    assert verified.status_code == 200, verified.text
    assert computed == [run[1]], verified.json()
