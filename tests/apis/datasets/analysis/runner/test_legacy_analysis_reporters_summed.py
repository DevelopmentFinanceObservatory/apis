"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import replace
from typing import Any

import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import REPORTING_ORGANISATION_COLUMN
from pydantic import MISSING

from dfo_apis.datasets.analysis.recipes.store import (
    LiveRecipeStore,
    RunWarnings,
)
from dfo_apis.datasets.analysis.roots.source import LiveRootSource
from dfo_apis.datasets.analysis.runner import answers as runner_answers
from dfo_apis.datasets.analysis.runner import computing, recording
from dfo_apis.datasets.analysis.runner import requests as analysis
from dfo_apis.datasets.analysis.runner.computing import (
    derived_facts_stamp,
)
from dfo_apis.datasets.analysis.runner.requests import (
    overlap_policy_key,
    overlapping_reporters,
)
from dfo_apis.datasets.doors.computed.analysis import AnalysisReady
from dfo_apis.datasets.doors.computed.derived_reads import (
    DerivedReads,
    manifest_body,
    read_derived_manifest,
)
from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.models.recipe import MAX_RECIPE_BYTES
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.versions.manifests.description_record import served_record
from dfo_apis.datasets.versions.storage.description_store import (
    LiveDescriptionStore,
    read_description,
)
from dfo_apis.datasets.versions.storage.version_lister import LiveVersionLister
from dfo_apis.datasets.wire.warnings import reporters_combined_message
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_data_tools.description.records.facts import CaveatFact
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from tests.apis.datasets._analysis_doubles import (
    Stores,
    source,
    step,
)
from tests.apis.datasets._groupby_doubles import (
    _APART,
    _LEDGER,
    _RECIPIENT,
    _SECOND_RECIPIENT,
    _SOLO_MEMBER,
    _SPLIT,
    _ledger_code_index,
    _ledger_coverage_service,
    _ledger_graph,
    _ledger_sdmx_transport,
    _ledger_spec,
)
from tests.apis.datasets._inventory_doubles import _InventoryRecordingArtifactStore
from tests.apis.datasets._release_doubles import IndexServingRelease
from tests.apis.datasets._render_inputs import SITE
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.analysis.runner.test_analysis_reporters_summed import (
    _COUNTED,
    _LEDGER_SPEC,
    _LEDGER_V1,
    _SUMMED,
    _THIRD,
    _WARNED,
    _combined,
    _ledger_frame,
    _ledger_source,
    _recipe_body,
    _run,
    _run_warnings,
    _values,
)
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.apis.datasets.serving.reads.test_serve_groupby_collapse import _ledger_client, _mint
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.data_tools.description._kit import validate_description
from tests.data_tools.materialise._ledger import NORTH, SOUTH, ledger_index


def test_a_sum_of_two_publishers_rows_warns_on_the_body_and_the_run_warning_row() -> None:
    """North's 100 and South's 80 sum to 180 and warn. The warning is stored beside the recipe
    under the policy the run read, and the recipe holds none. A request whose `include` leaves
    out `summary` keeps the warning."""
    stores = Stores()

    result = _run(stores, _SUMMED, _ledger_source(stores))

    body = result.body()
    assert _values(stores, result) == [180.0]
    assert body["warnings"] == _COUNTED
    assert "warnings" not in _recipe_body(stores, result)
    policy = overlapping_reporters(ledger_index(reporters=True))
    assert {NORTH, SOUTH} <= policy
    assert _run_warnings(stores, result) == [
        RunWarnings(
            policy_key=overlap_policy_key(policy),
            overlapping_reporters=policy,
            summed_reporters=frozenset({frozenset({NORTH, SOUTH})}),
            warnings=tuple(_COUNTED),
        )
    ]
    lean = AnalysisReady.model_validate({**body, "summary": None}).model_dump(mode="json")
    assert "summary" not in lean
    assert lean["warnings"] == _COUNTED


def _manifest_warnings(
    stores: Stores, ref: Any, *, serving: frozenset[str] | None = None
) -> list[dict[str, Any]]:
    """The derived manifest's `warnings` of `ref` under `serving`, by default the Ledger's
    overlap policy."""
    reads = DerivedReads(
        snapshot_reader=stores.snapshot_reader,
        version_writer=stores.version_writer,
        artifact_store=stores.artifact_store,
        recipe_reader=stores.recipe_store,
        facts_stamp=derived_facts_stamp(serving_facts_stamp(ledger_index())),
        now=lambda: stores.now,
        frame1_max_bytes=DatasetsBuildSettings().frame1_decode_max_bytes,
    )
    facts = read_derived_manifest(
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        reads=reads,
        site=SITE,
        serving_policy=overlapping_reporters(ledger_index()) if serving is None else serving,
    )
    return manifest_body(facts)["warnings"]


def test_a_stored_warning_outlives_a_release_dropping_a_reporter_its_sum_never_read() -> None:
    """A run under a policy naming North, South and a third publisher sums North's and
    South's rows. A later release drops the third publisher: the frame still adds North's and
    South's accounts, so its manifest still warns. Dropping South leaves no two of the summed
    reporters, and the warning goes."""
    stores = Stores()
    roots = source(
        stores,
        frames={(_LEDGER_SPEC, _LEDGER_V1): _ledger_frame()},
        newest={_LEDGER_SPEC: _LEDGER_V1},
        code_index=ledger_index((NORTH, SOUTH, _THIRD)),
    )
    stored = _run(stores, _SUMMED, roots).evaluation.ref
    without_third = overlapping_reporters(ledger_index())

    assert _THIRD not in without_third
    assert _manifest_warnings(stores, stored, serving=without_third) == _COUNTED
    assert _manifest_warnings(stores, stored, serving=without_third - {SOUTH}) == []


def test_a_derived_root_of_a_warned_run_carries_the_warning_on_its_manifest_and_onward() -> None:
    stores = Stores()
    roots = _ledger_source(stores)
    stored = _run(stores, _SUMMED, roots).evaluation.ref

    warnings = _manifest_warnings(stores, stored)
    onward = _run(stores, step("rank", stored.model_dump(), rank_by=["destination"]), roots)

    assert warnings == _COUNTED
    assert onward.body()["warnings"] == _WARNED


def test_a_rerun_under_one_policy_with_a_reworded_message_is_what_the_manifest_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later release words `reporters_summed` anew. The next run of the stored frame under
    the same policy replaces its row's text, so the manifest serves the run's own wording."""
    stores = Stores()
    roots = _ledger_source(stores)
    monkeypatch.setattr(analysis, "reporters_summed_message", lambda: "An earlier wording.")
    first = _run(stores, _SUMMED, roots)
    monkeypatch.undo()

    second = _run(stores, _SUMMED, roots)

    assert second.evaluation.ref == first.evaluation.ref
    assert second.body()["warnings"] == _COUNTED
    assert _manifest_warnings(stores, second.evaluation.ref) == _COUNTED


_COMBINED = [
    {
        "code": "reporters_combined",
        "severity": "warn",
        "message": reporters_combined_message(2),
        "reporting_organisation_count": 2,
    }
]


@pytest.mark.parametrize(
    "rendering",
    [{"columns": [], "groupby": {"by": ["recipient"], "op": "sum"}}, {"columns": []}],
    ids=["stated-sum", "implied-sum"],
)
def test_a_rank_over_a_frame_of_two_reporters_side_by_side_inherits_reporters_combined(
    rendering: dict[str, Any],
) -> None:
    """North files Kenya's row and South Uganda's. The root's groupby by recipient, stated or
    implied by a rank naming no `stat_var`, sums no two reporters' rows, and a rank over it
    adds nothing across reporters but keeps both rows: the answer and its derived manifest,
    which reads the run warning row, warn `reporters_combined` counting the two its frame
    holds. The stored description holds no count, and the description a read serves from the
    manifest's warnings counts them on its top step with one caveat naming no step."""
    store = FakeVersionRecordDatasetStore()
    client = _ledger_client(
        declared=_APART,
        absent_zero=True,
        version_store=store,
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    root = {"spec_id": spec_id, "content_version": raw["content_version"], "rendering": rendering}
    tree = {
        "verb": "rank",
        "arguments": {"rank_by": ["recipient"], "aggregation": "sum"},
        "inputs": {"data": root},
    }

    response = client.post("/api/datasets/analysis", json={"tree": tree})

    assert response.status_code == 200, response.text
    assert response.json()["warnings"] == _COMBINED
    (member,) = response.json()["ref"]["members"]
    path = f"/api/datasets/derived/{member['spec']['spec_id']}/{member['content_version']}"
    assert client.get(path).json()["warnings"] == _COMBINED
    with store.transaction() as tx:
        record = read_description(
            tx, id=member["spec"]["spec_id"], content_version=member["content_version"]
        )
    assert record is not None and record.steps is not None
    assert [one.reporters_combined for one in record.steps] == [MISSING, MISSING]
    assert record.caveats == []
    served = served_record(record, warnings=client.get(path).json()["warnings"])
    assert [one.reporters_combined for one in served.steps or []] == [MISSING, 2]
    assert served.caveats == [CaveatFact(kind="reporters_combined", count=2)]


def test_an_answer_stored_before_answers_warned_reporters_combined_is_not_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An answer stored under format 12 by an image that raised no `reporters_combined` states
    no warning. The request keys of the current format (`analysis.ANSWER_FORMAT`) never name
    it, so the same tree is computed again and warns."""
    store = FakeVersionRecordDatasetStore()
    client = _ledger_client(
        declared=_APART,
        absent_zero=True,
        version_store=store,
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    root = {"spec_id": spec_id, "content_version": raw["content_version"]}
    tree = {
        "verb": "rank",
        "arguments": {"rank_by": ["recipient"], "aggregation": "sum"},
        "inputs": {"data": {**root, "rendering": {"columns": []}}},
    }
    with monkeypatch.context() as earlier:
        earlier.setattr(computing, "ANSWER_FORMAT", "analysis_answer/12")
        earlier.setattr(runner_answers, "ANSWER_FORMAT", "analysis_answer/12")
        earlier.setattr(analysis, "analysis_warnings", lambda *_args, **_kwargs: [])
        earlier.setattr(recording, "analysis_warnings", lambda *_args, **_kwargs: [])
        stored = client.post("/api/datasets/analysis", json={"tree": tree})

    answered = client.post("/api/datasets/analysis", json={"tree": tree})

    assert stored.status_code == answered.status_code == 200, answered.text
    assert stored.json()["warnings"] == []
    assert answered.json()["warnings"] == _COMBINED


def test_a_filter_over_a_raw_frame_of_two_reporters_keeping_both_warns_reporters_combined() -> None:
    """A filter keeps the raw root's StatVars, so the root stays the raw version, and keeps
    North's and South's rows, so the answer counts both side by side."""
    store = FakeVersionRecordDatasetStore()
    client = _ledger_client(
        declared=_APART,
        absent_zero=True,
        version_store=store,
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    root = {"spec_id": spec_id, "content_version": raw["content_version"]}
    tree = {
        "verb": "filter",
        "arguments": {
            "predicates": [
                {"kind": "ordered_threshold", "column": "time_period", "op": "gte", "value": "2000"}
            ]
        },
        "inputs": {"data": root},
    }

    response = client.post("/api/datasets/analysis", json={"tree": tree})

    assert response.status_code == 200, response.text
    (member,) = response.json()["ref"]["members"]
    assert [read["rendering"].get("groupby") for read in member["roots"]] == [None]
    assert response.json()["warnings"] == _COMBINED


@pytest.mark.parametrize(
    ("verb", "arguments", "count"),
    [
        pytest.param(
            "filter",
            {
                "predicates": [
                    {
                        "kind": "ordered_threshold",
                        "column": "time_period",
                        "op": "gte",
                        "value": "2000",
                    }
                ]
            },
            2,
            id="filter-keeping-both",
        ),
        pytest.param(
            "filter",
            {
                "predicates": [
                    {"kind": "category_match", "column": "recipient", "values": [_RECIPIENT]}
                ]
            },
            0,
            id="filter-to-one-publisher",
        ),
        pytest.param("rank", {"rank_by": ["recipient"]}, 2, id="rank-all"),
        pytest.param("rank", {"rank_by": ["recipient"], "limit": 1}, 0, id="rank-top-1"),
    ],
)
def test_an_answer_counts_the_reporting_organisations_its_own_rows_name(
    verb: str, arguments: dict[str, Any], count: int
) -> None:
    """North files Kenya's 1000 and South Uganda's 500, so the raw root's version sets two
    reporting organisations side by side. An answer keeping both reporters' rows warns
    `reporters_combined` counting them, and one keeping one publisher's rows, Kenya's alone
    or the top-ranked recipient, warns nothing, though its root holds both."""
    store = FakeVersionRecordDatasetStore()
    client = _ledger_client(
        declared=_APART,
        absent_zero=True,
        version_store=store,
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    root = {"spec_id": spec_id, "content_version": raw["content_version"]}
    tree = {"verb": verb, "arguments": arguments, "inputs": {"data": root}}

    response = client.post("/api/datasets/analysis", json={"tree": tree})

    assert response.status_code == 200, response.text
    assert response.json()["warnings"] == (_combined(count) if count else [])


def test_a_served_root_that_selects_columns_reads_its_reporters_and_records_the_posted_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """North files member A's series and South member B's. The root's frame-layout file keeps
    `reporting_organisation` though its `columns` leave it out, so the engine reads each row's
    reporter, and the root records the list the caller posted. The engine sums no two StatVars,
    so a sum adding two reporters' rows needs both on one StatVar, which this register does
    not file."""
    read: list[Frame] = []

    def reading(self: LiveRootSource, root: Any) -> Frame:
        frame = _read(self, root)
        read.append(frame)
        return frame

    _read = LiveRootSource.read
    monkeypatch.setattr(LiveRootSource, "read", reading)
    store = FakeVersionRecordDatasetStore()
    client = _ledger_client(
        version_store=store,
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id, sidecar = _ledger_spec()
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    columns = ["provenance", "recipient", "stat_var", "time_period", "unit", "value"]
    root = {
        "spec_id": spec_id,
        "content_version": raw["content_version"],
        "rendering": {"columns": columns},
    }
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["recipient", "stat_var"]},
        "inputs": {"data": root},
    }

    response = client.post("/api/datasets/analysis", json={"tree": tree})

    assert response.status_code == 200, response.text
    (frame,) = read
    assert frame.table.column(REPORTING_ORGANISATION_COLUMN).to_pylist() == [NORTH, SOUTH]
    member = response.json()["ref"]["members"][0]
    derived = client.get(
        f"/api/datasets/derived/{member['spec']['spec_id']}/{member['content_version']}"
    ).json()
    (record,) = derived["recipe"]["roots"]
    assert record["options"]["columns"] == columns


@pytest.mark.parametrize(
    "overlapping", [pytest.param(True, id="overlap"), pytest.param(False, id="no-overlap")]
)
def test_a_served_sum_of_one_stat_var_two_members_file_warns_on_the_body_and_the_manifest(
    overlapping: bool,
) -> None:
    """North files member A's 1,000 at Kenya and South its 400 at Uganda, one StatVar at two
    series keys. A sum by `stat_var` implies no root groupby, so the warning comes from the
    engine matching the served file's `reporting_organisation` cells against the release's
    policy set. A dataset declaring no overlap sums the same rows and does not warn."""
    store = FakeVersionRecordDatasetStore()
    client = _ledger_client(
        declared=replace(_SPLIT, overlapping=overlapping),
        version_store=store,
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": {"spec_id": spec_id, "content_version": raw["content_version"]}},
    }

    response = client.post("/api/datasets/analysis", json={"tree": tree})

    assert response.status_code == 200, response.text
    (member,) = response.json()["ref"]["members"]
    path = f"/api/datasets/derived/{member['spec']['spec_id']}/{member['content_version']}"
    served = client.get(f"{path}/file?format=parquet&bundle=false&layout=frame")
    assert served.status_code == 200, served.text
    assert pq.read_table(io.BytesIO(served.content)).column("value").to_pylist() == [1400.0]
    warned = _COUNTED if overlapping else []
    assert response.json()["warnings"] == warned
    assert client.get(path).json()["warnings"] == warned
    bundle = client.get(f"{path}/file")
    assert bundle.status_code == 200, bundle.text
    readme = zipfile.ZipFile(io.BytesIO(bundle.content)).read("README.md").decode()
    assert ("## Before you use the figures" in readme) is overlapping
    assert all(warning["message"] in readme for warning in warned)


def test_a_release_declaring_the_overlap_reruns_a_stored_answer_and_warns() -> None:
    """A sum answered and stored under a code index declaring no overlap runs again once the
    release declares it, since the overlap the engine reads is part of the request key: the
    second 200 body warns, and the run stores the warning on the recipe the manifest reads."""
    store = FakeVersionRecordDatasetStore()
    release = IndexServingRelease(_ledger_code_index(replace(_SPLIT, overlapping=False)))
    client = _ledger_client(
        declared=_SPLIT,
        version_store=store,
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
        release=release,
    )
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": {"spec_id": spec_id, "content_version": raw["content_version"]}},
    }
    first = client.post("/api/datasets/analysis", json={"tree": tree})
    assert first.status_code == 200, first.text
    assert first.json()["warnings"] == []
    (member,) = first.json()["ref"]["members"]
    path = f"/api/datasets/derived/{member['spec']['spec_id']}/{member['content_version']}"
    assert client.get(path).json()["warnings"] == []

    release.serve(_ledger_code_index(_SPLIT))
    second = client.post("/api/datasets/analysis", json={"tree": tree})

    assert second.status_code == 200, second.text
    assert second.json()["ref"]["members"] == [member]
    assert second.json()["warnings"] == _COUNTED
    assert client.get(path).json()["warnings"] == _COUNTED


_PUBLISHER = "principal-publisher"


_AUTH = {"x-dfo-principal": _PUBLISHER}


def _split_rig(store: FakeVersionRecordDatasetStore) -> tuple[Any, dict[str, Any]]:
    """A client over `_SPLIT` whose publish and recipe doors take `_PUBLISHER`, and the
    analysis tree summing its one StatVar over both members' rows."""
    client = _ledger_client(
        declared=_SPLIT,
        version_store=store,
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
        settings=DatasetsBuildSettings(first_party_principal=_PUBLISHER),
    )
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    root = {"spec_id": spec_id, "content_version": raw["content_version"]}
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": root},
    }
    return client, tree


def test_a_run_of_a_frame_a_client_published_first_warns_and_leaves_the_posted_recipe() -> None:
    """A client publishes the frame of a warned sum with its recipe before any run. The next
    run of the sum stores its warning beside that recipe, which the manifest reads, and leaves
    the recipe as posted, so its `left_out` stays the client's null. A later client write of
    the recipe leaves the warning."""
    learned, tree = _split_rig(FakeVersionRecordDatasetStore())
    answered = learned.post("/api/datasets/analysis", json={"tree": tree})
    assert answered.status_code == 200, answered.text
    (member,) = answered.json()["ref"]["members"]
    spec_id, content_version = member["spec"]["spec_id"], member["content_version"]
    frames = f"/api/datasets/frames/{spec_id}/{content_version}"
    derived = f"/api/datasets/derived/{spec_id}/{content_version}"
    recipe = learned.get(f"{frames}/recipe", headers=_AUTH).json()
    served = learned.get(f"{derived}/file?format=parquet&bundle=false&layout=frame")
    # A publish may not state `status`, which the door reserves.
    rows = [
        {column: cell for column, cell in row.items() if column != "status"}
        for row in pq.read_table(io.BytesIO(served.content)).to_pylist()
    ]
    posted = {k: v for k, v in recipe.items() if k != "left_out"}

    client, tree = _split_rig(FakeVersionRecordDatasetStore())
    published = client.post(
        "/api/datasets/frames/publish",
        json={
            "spec_id": spec_id,
            "content_version": content_version,
            "role_keys": [],
            "rows": rows,
            "input_content_versions": [tree["inputs"]["data"]["content_version"]],
            "recipe": posted,
        },
        headers=_AUTH,
    )
    assert published.status_code == 200, published.text
    assert client.get(derived).json()["warnings"] == []

    rerun = client.post("/api/datasets/analysis", json={"tree": tree})

    assert rerun.status_code == 200, rerun.text
    assert rerun.json()["ref"]["members"] == [member]
    manifest = client.get(derived).json()
    assert manifest["warnings"] == _COUNTED
    assert (manifest["left_out"], manifest["left_out_complete"]) == (None, None)
    assert client.get(f"{frames}/recipe", headers=_AUTH).json() == posted
    put = client.put(f"{frames}/recipe", json=posted, headers=_AUTH)
    assert put.status_code == 200, put.text
    assert client.get(derived).json()["warnings"] == _COUNTED


def _compact(recipe: dict[str, Any]) -> bytes:
    return json.dumps(recipe, separators=(",", ":"), ensure_ascii=False).encode()


def test_a_run_of_a_frame_whose_posted_recipe_is_full_size_warns_and_leaves_it_as_posted() -> None:
    """A client publishes a warned sum's frame and then PUTs its recipe at exactly
    `MAX_RECIPE_BYTES`, padded in a tree member the normal form leaves out. An Analysis run of
    the same sum answers 200 with the warning, the derived manifest answers 200 with it, and
    the stored recipe is the posted one byte for byte."""
    learned, tree = _split_rig(FakeVersionRecordDatasetStore())
    answered = learned.post("/api/datasets/analysis", json={"tree": tree})
    assert answered.status_code == 200, answered.text
    (member,) = answered.json()["ref"]["members"]
    spec_id, content_version = member["spec"]["spec_id"], member["content_version"]
    frames = f"/api/datasets/frames/{spec_id}/{content_version}"
    derived = f"/api/datasets/derived/{spec_id}/{content_version}"
    recipe = learned.get(f"{frames}/recipe", headers=_AUTH).json()
    served = learned.get(f"{derived}/file?format=parquet&bundle=false&layout=frame")
    rows = [
        {column: cell for column, cell in row.items() if column != "status"}
        for row in pq.read_table(io.BytesIO(served.content)).to_pylist()
    ]
    posted = {k: v for k, v in recipe.items() if k != "left_out"}
    posted["tree"] = {**posted["tree"], "pad": ""}
    posted["tree"]["pad"] = "x" * (MAX_RECIPE_BYTES - len(_compact(posted)))
    assert len(_compact(posted)) == MAX_RECIPE_BYTES

    client, tree = _split_rig(FakeVersionRecordDatasetStore())
    published = client.post(
        "/api/datasets/frames/publish",
        json={
            "spec_id": spec_id,
            "content_version": content_version,
            "role_keys": [],
            "rows": rows,
            "input_content_versions": [tree["inputs"]["data"]["content_version"]],
        },
        headers=_AUTH,
    )
    assert published.status_code == 200, published.text
    put = client.put(f"{frames}/recipe", json=posted, headers=_AUTH)
    assert put.status_code == 200, put.text

    rerun = client.post("/api/datasets/analysis", json={"tree": tree})

    assert rerun.status_code == 200, rerun.text
    assert rerun.json()["ref"]["members"] == [member]
    assert rerun.json()["warnings"] == _COUNTED
    manifest = client.get(derived)
    assert manifest.status_code == 200, manifest.text
    assert manifest.json()["warnings"] == _COUNTED
    stored = client.get(f"{frames}/recipe", headers=_AUTH).json()
    assert _compact(stored) == _compact(posted)


def test_a_stored_answer_embeds_the_warnings_of_its_own_policy_over_a_subset_policys_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One instance serves the Ledger's overlap as North and South, and a second as those and
    one more member, a policy holding the first. The first runs the sum under an older wording
    of `reporters_summed`; the second runs it, then hits its stored answer with `include:
    ["manifest"]`. The embedded manifest lists the warning once, as the second's run words it,
    equal to the stored answer's."""
    store, specs = FakeVersionRecordDatasetStore(), FakeDatasetStore()
    artifacts = _InventoryRecordingArtifactStore(inventory=LiveArtifactInventory(store=store))
    narrow = _ledger_code_index(_SPLIT)
    wide = CodeIndex(
        stamp=narrow.stamp,
        declarations=tuple(narrow.declarations.values()),
        codes=narrow.codes,
        statvars=narrow.statvars,
        datasets=tuple(narrow.datasets.values()),
        dataset_members={_LEDGER: (*_SPLIT.members, _SOLO_MEMBER)},
    )
    assert overlapping_reporters(narrow) < overlapping_reporters(wide)

    def instance(code_index: CodeIndex) -> Any:
        return _client(
            graph=_ledger_graph(declared=_SPLIT),
            sdmx_transport=_ledger_sdmx_transport(_SPLIT),
            store=specs,
            version_store=store,
            artifact_store=artifacts,
            release=IndexServingRelease(code_index),
            coverage=_ledger_coverage_service(_SPLIT),
            recipe_store=LiveRecipeStore(store=store),
            version_lister=LiveVersionLister(store=store),
        )

    first, second = instance(narrow), instance(wide)
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    raw = _mint(first, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": {"spec_id": spec_id, "content_version": raw["content_version"]}},
    }
    request = {"tree": tree, "include": ["manifest"]}
    monkeypatch.setattr(analysis, "reporters_summed_message", lambda: "An earlier wording.")
    older = first.post("/api/datasets/analysis", json=request)
    assert older.status_code == 200, older.text
    monkeypatch.undo()
    computed = second.post("/api/datasets/analysis", json=request)
    assert computed.status_code == 200, computed.text

    hit = second.post("/api/datasets/analysis", json=request)

    assert hit.status_code == 200, hit.text
    with store.transaction() as tx:
        assert len(tx.fetch_all("SELECT request_key FROM datasets.analysis_answer")) == 2
        assert len(tx.fetch_all("SELECT policy_key FROM datasets.frame_run_warning")) == 2
    assert hit.json()["ref"] == computed.json()["ref"] == older.json()["ref"]
    assert hit.json()["warnings"] == hit.json()["manifest"]["warnings"] == _COUNTED


def test_two_instances_serving_different_overlap_policies_each_answer_their_own_warnings() -> None:
    """Two instances over one store, one serving a code index declaring the Ledger's overlap
    and one declaring none, run and hit the same sum in turn. Each stored or computed answer's
    `warnings` equal the derived manifest's under that instance's index, both embedded in the
    answer and read on their own: the declaring instance warns at every step, the other never,
    whatever the other instance stored last."""
    store, specs = FakeVersionRecordDatasetStore(), FakeDatasetStore()
    artifacts = _InventoryRecordingArtifactStore(inventory=LiveArtifactInventory(store=store))

    def instance(overlapping: bool) -> Any:
        return _client(
            graph=_ledger_graph(declared=_SPLIT),
            sdmx_transport=_ledger_sdmx_transport(_SPLIT),
            store=specs,
            version_store=store,
            artifact_store=artifacts,
            release=IndexServingRelease(
                _ledger_code_index(replace(_SPLIT, overlapping=overlapping))
            ),
            coverage=_ledger_coverage_service(_SPLIT),
            recipe_store=LiveRecipeStore(store=store),
            version_lister=LiveVersionLister(store=store),
        )

    declaring, plain = instance(True), instance(False)
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    raw = _mint(declaring, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": {"spec_id": spec_id, "content_version": raw["content_version"]}},
    }
    request = {"tree": tree, "include": ["summary", "manifest"]}
    pairs: set[tuple[str, str]] = set()

    def answers(client: Any) -> list[dict[str, Any]]:
        answered = client.post("/api/datasets/analysis", json=request)
        assert answered.status_code == 200, answered.text
        body = answered.json()
        (member,) = body["ref"]["members"]
        pair = (member["spec"]["spec_id"], member["content_version"])
        pairs.add(pair)
        manifest = client.get(f"/api/datasets/derived/{pair[0]}/{pair[1]}")
        assert manifest.status_code == 200, manifest.text
        assert body["warnings"] == body["manifest"]["warnings"] == manifest.json()["warnings"]
        return body["warnings"]

    for client, warned in [
        (declaring, _COUNTED),
        (plain, []),
        (declaring, _COUNTED),
        (plain, []),
        (declaring, _COUNTED),
    ]:
        assert answers(client) == warned
    assert len(pairs) == 1


def _apart_rank_client(store: FakeVersionRecordDatasetStore, *, overlapping: bool = True) -> Any:
    """A client over the Ledger's two reporters kept apart, sharing `store`, under a code index
    declaring the Ledger's overlap when `overlapping`."""
    return _client(
        graph=_ledger_graph(declared=_APART),
        sdmx_transport=_ledger_sdmx_transport(_APART),
        store=FakeDatasetStore(),
        version_store=store,
        artifact_store=_InventoryRecordingArtifactStore(
            inventory=LiveArtifactInventory(store=store)
        ),
        release=IndexServingRelease(
            _ledger_code_index(replace(_APART, overlapping=overlapping), absent_zero=True)
        ),
        coverage=_ledger_coverage_service(_APART),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
        description_store=LiveDescriptionStore(store=store),
        settings=DatasetsBuildSettings(first_party_principal=_PUBLISHER),
    )


def _ranked(client: Any, *, run: bool = True) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Mint the Ledger's two reporters, run their rank by recipient unless not `run`, and
    return its tree, its answer's member, empty when not run, and the raw version it reads."""
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    tree = {
        "verb": "rank",
        "arguments": {"rank_by": ["recipient"], "aggregation": "sum"},
        "inputs": {
            "data": {
                "spec_id": spec_id,
                "content_version": raw["content_version"],
                "rendering": {"columns": []},
            }
        },
    }
    if not run:
        return tree, {}, raw["content_version"]
    answered = client.post("/api/datasets/analysis", json={"tree": tree})
    assert answered.status_code == 200, answered.text
    (member,) = answered.json()["ref"]["members"]
    return tree, member, raw["content_version"]


def _posted_steps(
    store: FakeVersionRecordDatasetStore, member: dict[str, Any], *, last: dict[str, Any]
) -> list[dict[str, Any]]:
    """The steps the pair's stored record holds, as a client posts them, with no reporter fact
    but `last` on the last step."""
    with store.transaction() as tx:
        record = read_description(
            tx, id=member["spec"]["spec_id"], content_version=member["content_version"]
        )
    assert record is not None and record.steps
    steps = [
        {
            k: v
            for k, v in step.model_dump(mode="json").items()
            if k not in ("reporters_summed", "reporters_combined")
        }
        for step in record.steps
    ]
    return [*steps[:-1], {**steps[-1], **last}]


def _publish_body(
    client: Any,
    store: FakeVersionRecordDatasetStore,
    member: dict[str, Any],
    steps: list[dict[str, Any]],
    *,
    role_keys: tuple[str, ...] = ("recipient",),
) -> dict[str, Any]:
    """The publish call of the pair `member` names, its frame as served and its inputs as
    `store` records them, stating `steps`."""
    spec_id, content_version = member["spec"]["spec_id"], member["content_version"]
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT input_content_versions FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
    assert row is not None
    inputs = row["input_content_versions"]
    served = client.get(
        f"/api/datasets/derived/{spec_id}/{content_version}/file"
        "?format=parquet&bundle=false&layout=frame"
    )
    rows = [
        {column: cell for column, cell in row.items() if column != "status"}
        for row in pq.read_table(io.BytesIO(served.content)).to_pylist()
    ]
    return {
        "spec_id": spec_id,
        "content_version": content_version,
        "role_keys": list(role_keys),
        "rows": rows,
        "input_content_versions": inputs if isinstance(inputs, list) else json.loads(inputs),
        "steps": steps,
    }


def _reporter_facts(client: Any, member: dict[str, Any]) -> tuple[list[Any], list[Any]]:
    """The reporter caveats of the pair's description, by kind and count, and each step's
    `reporters_summed` and `reporters_combined`."""
    spec_id, content_version = member["spec"]["spec_id"], member["content_version"]
    description = client.get(f"/api/datasets/{spec_id}/{content_version}/description")
    assert description.status_code == 200, description.text
    validate_description(description.json())
    return (
        [
            (caveat["kind"], caveat.get("count"))
            for caveat in description.json()["caveats"]
            if caveat["kind"] in ("reporters_summed", "reporters_combined")
        ],
        [
            (step.get("reporters_summed"), step.get("reporters_combined"))
            for step in description.json()["steps"]
        ],
    )


@pytest.mark.parametrize("stated", [True, False], ids=["with-the-count", "without-it"])
def test_a_republish_of_a_run_s_pair_is_accepted_with_or_without_its_reporter_count(
    stated: bool,
) -> None:
    """A client republishes the pair an Analysis run published, with the steps its description
    states, the run's `reporters_combined` count on the last step or not. The count is no fact
    a republish must repeat: a read states it from the serving run row, so the republish is
    accepted and the description still states it."""
    store = FakeVersionRecordDatasetStore()
    client = _apart_rank_client(store)
    _tree, member, _raw = _ranked(client)
    steps = _posted_steps(store, member, last={"reporters_combined": 2} if stated else {})

    published = client.post(
        "/api/datasets/frames/publish",
        json=_publish_body(client, store, member, steps),
        headers=_AUTH,
    )

    assert published.status_code == 200, published.text
    assert _reporter_facts(client, member) == (
        [("reporters_combined", 2)],
        [(None, None), (None, 2)],
    )


def test_a_client_s_posted_reporters_summed_is_refused_and_the_run_row_decides() -> None:
    """A client publishes a frame of two reporters side by side first, its steps claiming the
    last step summed them. The door refuses the flag, which only a run states, and records
    nothing. The run of the same tree then raises `reporters_combined`, and the description
    states what the run row states: the combined count, and no `reporters_summed` caveat or
    step flag."""
    learned_store = FakeVersionRecordDatasetStore()
    learned = _apart_rank_client(learned_store)
    _tree, member, raw = _ranked(learned)
    posted = _posted_steps(learned_store, member, last={"reporters_summed": True})
    body = _publish_body(learned, learned_store, member, posted)

    client = _apart_rank_client(FakeVersionRecordDatasetStore())
    tree, _member, minted = _ranked(client, run=False)
    assert minted == raw
    published = client.post("/api/datasets/frames/publish", json=body, headers=_AUTH)
    assert published.status_code == 400, published.text
    assert published.json()["pointer"] == f"/steps/{len(posted) - 1}/reporters_summed"
    rerun = client.post("/api/datasets/analysis", json={"tree": tree})
    assert rerun.status_code == 200, rerun.text
    assert rerun.json()["ref"]["members"] == [member]

    assert _reporter_facts(client, member) == (
        [("reporters_combined", 2)],
        [(None, None), (None, 2)],
    )


def test_a_republish_of_a_summed_run_s_described_steps_is_accepted() -> None:
    """A run sums two reporters and its record flags the sum. A client republishing the steps
    the description serves, flag included, is accepted: the record holds its steps, so the
    posted ones are compared as wording and the run row still decides."""
    store = FakeVersionRecordDatasetStore()
    client = _split_instance(
        store, _InventoryRecordingArtifactStore(inventory=LiveArtifactInventory(store=store))
    )
    _tree, member = _summed_run(client)
    steps = _posted_steps(store, member, last={"reporters_summed": True})

    published = client.post(
        "/api/datasets/frames/publish",
        json=_publish_body(client, store, member, steps, role_keys=()),
        headers=_AUTH,
    )

    assert published.status_code == 200, published.text
    assert _reporter_facts(client, member)[0] == [("reporters_summed", None)]


def _split_instance(
    store: FakeVersionRecordDatasetStore, artifacts: Any, *, overlapping: bool = True
) -> Any:
    """A client over `_SPLIT` sharing `store` and `artifacts`, under a code index declaring the
    Ledger's overlap when `overlapping`, whose publish door takes `_PUBLISHER`."""
    return _ledger_client(
        declared=replace(_SPLIT, overlapping=overlapping),
        version_store=store,
        artifact_store=artifacts,
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
        description_store=LiveDescriptionStore(store=store),
        settings=DatasetsBuildSettings(first_party_principal=_PUBLISHER),
    )


def _summed_run(client: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Mint `_SPLIT` and run the sum of its one StatVar over both members' rows, returning the
    tree and its answer's member."""
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": {"spec_id": spec_id, "content_version": raw["content_version"]}},
    }
    answered = client.post("/api/datasets/analysis", json={"tree": tree})
    assert answered.status_code == 200, answered.text
    (member,) = answered.json()["ref"]["members"]
    return tree, member


def test_a_republish_of_the_steps_served_after_the_policy_drops_the_dataset_is_accepted() -> None:
    """A run under a code index declaring the Ledger overlapping stores its sum's steps. Under
    one declaring nothing, the description serves them with no `reporters_summed`, and a
    client republishing those steps is accepted: reporter verdicts are no stored fact a
    republish must repeat."""
    store = FakeVersionRecordDatasetStore()
    artifacts = _InventoryRecordingArtifactStore(inventory=LiveArtifactInventory(store=store))
    declaring = _split_instance(store, artifacts)
    plain = _split_instance(store, artifacts, overlapping=False)
    _tree, member = _summed_run(declaring)
    spec_id, content_version = member["spec"]["spec_id"], member["content_version"]
    warnings = plain.get(f"/api/datasets/derived/{spec_id}/{content_version}").json()["warnings"]
    assert warnings == []
    with store.transaction() as tx:
        record = read_description(tx, id=spec_id, content_version=content_version)
    assert record is not None
    served = served_record(record, warnings=warnings)
    steps = [step.model_dump(mode="json") for step in served.steps or []]

    published = plain.post(
        "/api/datasets/frames/publish",
        json=_publish_body(plain, store, member, steps, role_keys=()),
        headers=_AUTH,
    )

    assert published.status_code == 200, published.text


def test_a_summed_run_of_a_frame_a_client_published_first_states_the_summed_caveat() -> None:
    """A client publishes a sum's frame first, its steps flagging no reporter verdict. The run
    of the same sum warns `reporters_summed`, and the description states that caveat on its
    top step from the run row, whatever the client's steps flagged."""
    learned_store = FakeVersionRecordDatasetStore()
    learned = _split_instance(
        learned_store,
        _InventoryRecordingArtifactStore(inventory=LiveArtifactInventory(store=learned_store)),
    )
    _tree, member = _summed_run(learned)
    body = _publish_body(
        learned, learned_store, member, _posted_steps(learned_store, member, last={}), role_keys=()
    )

    store = FakeVersionRecordDatasetStore()
    client = _split_instance(
        store, _InventoryRecordingArtifactStore(inventory=LiveArtifactInventory(store=store))
    )
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    published = client.post("/api/datasets/frames/publish", json=body, headers=_AUTH)
    assert published.status_code == 200, published.text
    _tree, rerun = _summed_run(client)
    assert rerun == member

    caveats, steps = _reporter_facts(client, member)
    assert caveats == [("reporters_summed", None)]
    assert steps[-1] == (True, None)
    assert all(step == (None, None) for step in steps[:-1])


def test_a_computed_frame_s_description_states_the_caveat_its_derived_manifest_serves() -> None:
    """One frame of two reporters side by side, run under a code index declaring the Ledger's
    overlap and then under one declaring none. Each instance's description of the frame states
    the `reporters_combined` caveat, and the count on its last step, that the derived manifest
    it serves states, read from the serving policy's run row (`derived.frame_warnings`), not
    the steps the first run published."""
    store, specs = FakeVersionRecordDatasetStore(), FakeDatasetStore()
    artifacts = _InventoryRecordingArtifactStore(inventory=LiveArtifactInventory(store=store))

    def instance(overlapping: bool) -> Any:
        return _client(
            graph=_ledger_graph(declared=_APART),
            sdmx_transport=_ledger_sdmx_transport(_APART),
            store=specs,
            version_store=store,
            artifact_store=artifacts,
            release=IndexServingRelease(
                _ledger_code_index(replace(_APART, overlapping=overlapping), absent_zero=True)
            ),
            coverage=_ledger_coverage_service(_APART),
            recipe_store=LiveRecipeStore(store=store),
            version_lister=LiveVersionLister(store=store),
            description_store=LiveDescriptionStore(store=store),
        )

    declaring, plain = instance(True), instance(False)
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    raw = _mint(declaring, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    root = {
        "spec_id": spec_id,
        "content_version": raw["content_version"],
        "rendering": {"columns": []},
    }
    tree = {
        "verb": "rank",
        "arguments": {"rank_by": ["recipient"], "aggregation": "sum"},
        "inputs": {"data": root},
    }

    def described(client: Any) -> tuple[list[dict[str, Any]], list[Any], list[Any]]:
        answered = client.post("/api/datasets/analysis", json={"tree": tree})
        assert answered.status_code == 200, answered.text
        (member,) = answered.json()["ref"]["members"]
        pair = (member["spec"]["spec_id"], member["content_version"])
        manifest = client.get(f"/api/datasets/derived/{pair[0]}/{pair[1]}")
        description = client.get(f"/api/datasets/{pair[0]}/{pair[1]}/description")
        assert description.status_code == 200, description.text
        validate_description(description.json())
        return (
            manifest.json()["warnings"],
            [
                caveat.get("count")
                for caveat in description.json()["caveats"]
                if caveat["kind"] == "reporters_combined"
            ],
            [step.get("reporters_combined") for step in description.json()["steps"]],
        )

    assert described(declaring) == (_COMBINED, [2], [None, 2])
    assert described(plain) == ([], [], [None, None])
    assert described(declaring) == (_COMBINED, [2], [None, 2])
