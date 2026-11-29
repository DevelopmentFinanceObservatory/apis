"""An analysis run warns `reporters_summed` when a value it computes adds the rows of two or
more reporting organisations of a dataset declaring `members_report_overlapping_accounts`, the
policy a Datasets groupby sum reads: on its 200 body whatever `include` names, on its stored
recipe, on the derived manifest of its frame, and on a run reading that frame as a root.

The roots are rows of `dataset/Ledger`, whose series `provenance/LedgerNorth` and
`provenance/LedgerSouth` file (`tests.materialise._ledger`).
"""

from __future__ import annotations

import io
from dataclasses import replace
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import Frame, build_frame_from_arrow
from dfo_frame_grammar.grammar import REPORTING_ORGANISATION_COLUMN

from datasets_api.analysis import AnalysisRequest, ResolvedRoot, run_analysis
from datasets_api.analysis_roots import LiveRootSource, root_reporters_summed
from datasets_api.config import DatasetsBuildSettings
from datasets_api.derived import DerivedReads, manifest_body, read_derived_manifest
from datasets_api.doors.analysis import AnalysisReady
from datasets_api.manifest_models import WarningModel
from datasets_api.recipe_store import LiveRecipeStore
from datasets_api.version_store import LiveVersionLister
from datasets_api.warnings import reporters_summed_message
from tests.materialise._ledger import LEDGER, NORTH, SOUTH, ledger_index

from ._analysis_doubles import AID, AID_V1, FakeRootSource, Stores, dataset, source, step
from ._release_doubles import IndexServingRelease
from ._version_record_store import FakeVersionRecordDatasetStore
from .test_serve_groupby_collapse import (
    _RECIPIENT,
    _SECOND_RECIPIENT,
    _SPLIT,
    _ledger_client,
    _ledger_code_index,
    _ledger_spec,
    _mint,
)

_LEDGER_SPEC = "spec_" + "c" * 32
_LEDGER_V1 = "cv_" + "4" * 32


_WARNED = [{"code": "reporters_summed", "severity": "warn", "message": reporters_summed_message()}]


def _ledger_frame() -> Frame:
    """Kenya's 2022 receipts as North reports 100 from the USA and South reports 80 from the
    UK, one flow two publishers can each account for."""
    rows = [("country/USA", NORTH, 100.0), ("country/GBR", SOUTH, 80.0)]
    table = pa.table(
        {
            "stat_var": ["dcid:Amount_Disbursed"] * len(rows),
            "financingRecipient": ["country/KEN"] * len(rows),
            "origin": [origin for origin, _, _ in rows],
            "time_period": ["2022"] * len(rows),
            "value": [value for _, _, value in rows],
            "unit": ["dcid:USDollar"] * len(rows),
            "provenance": [LEDGER] * len(rows),
            REPORTING_ORGANISATION_COLUMN: [member for _, member, _ in rows],
        }
    )
    return build_frame_from_arrow(table, role_keys=["financingRecipient", "origin"])


def _ledger_source(stores: Stores, *, reporters: bool = True) -> FakeRootSource:
    return source(
        stores,
        frames={(_LEDGER_SPEC, _LEDGER_V1): _ledger_frame()},
        newest={_LEDGER_SPEC: _LEDGER_V1},
        code_index=ledger_index(reporters=reporters),
    )


_SUMMED = step(
    "aggregate", dataset(_LEDGER_SPEC, _LEDGER_V1), aggregation="sum", group_by=["destination"]
)


def _run(stores: Stores, tree: dict, root_source: Any) -> Any:
    request = AnalysisRequest.model_validate({"tree": tree})
    return run_analysis(request, source=root_source, stores=stores.analysis())


def _values(result: Any) -> list[float]:
    return result.evaluation.frame.table.column("value").to_pylist()


def _recipe_body(stores: Stores, result: Any) -> dict[str, Any]:
    ref = result.evaluation.ref
    record = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    assert record is not None
    return dict(record.body)


def test_a_sum_of_two_publishers_rows_warns_on_the_body_and_the_recipe() -> None:
    """North's 100 and South's 80 sum to 180 and warn. A request whose
    `include` leaves out `summary` keeps the warning."""
    stores = Stores()

    result = _run(stores, _SUMMED, _ledger_source(stores))

    body = result.body()
    assert _values(result) == [180.0]
    assert body["warnings"] == _WARNED
    assert _recipe_body(stores, result)["warnings"] == _WARNED
    lean = AnalysisReady.model_validate({**body, "summary": None}).model_dump(mode="json")
    assert "summary" not in lean
    assert lean["warnings"] == _WARNED


def test_an_inner_sum_warns_under_a_top_step_that_adds_nothing() -> None:
    """A filter over the sum adds no value, and the sum beneath it warns."""
    stores = Stores()
    tree = step(
        "filter",
        _SUMMED,
        predicates=[
            {"kind": "category_match", "column": "financingRecipient", "values": ["country/KEN"]}
        ],
    )

    result = _run(stores, tree, _ledger_source(stores))

    assert _values(result) == [180.0]
    assert result.body()["warnings"] == _WARNED


def test_a_sum_over_a_dataset_declaring_no_overlap_does_not_warn() -> None:
    stores = Stores()

    result = _run(stores, _SUMMED, _ledger_source(stores, reporters=False))

    assert _values(result) == [180.0]
    assert result.body()["warnings"] == []
    assert "warnings" not in _recipe_body(stores, result)


def test_a_derived_root_of_a_warned_run_carries_the_warning_on_its_manifest_and_onward() -> None:
    stores = Stores()
    roots = _ledger_source(stores)
    stored = _run(stores, _SUMMED, roots).evaluation.ref
    reads = DerivedReads(
        snapshot_reader=stores.snapshot_reader,
        version_writer=stores.version_writer,
        artifact_store=stores.artifact_store,
        recipe_reader=stores.recipe_store,
        enrichment=stores.analysis().enrichment,
        now=lambda: stores.now,
        fold_max_rows=1_000_000,
    )

    manifest = manifest_body(
        read_derived_manifest(
            spec_id=stored.spec_id, content_version=stored.content_version, reads=reads
        )
    )
    onward = _run(stores, step("rank", stored.model_dump(), rank_by=["destination"]), roots)

    assert manifest["warnings"] == _WARNED
    assert onward.body()["warnings"] == _WARNED


class _SummedRootSource(FakeRootSource):
    """A source whose every root's version warns `reporters_summed`, as a groupby sum over
    the Ledger records it."""

    def resolve(self, root: Any, **kwargs: Any) -> ResolvedRoot:
        return replace(super().resolve(root, **kwargs), reporters_summed=True)


def test_a_root_whose_version_summed_several_publishers_warns() -> None:
    """The root's own sum folded several publishers' rows, so its `reporting_organisation`
    cells are gone and the run warns from the root's own warning."""
    stores = Stores()
    plain = source(stores)
    roots = _SummedRootSource(frames=plain.frames, newest=plain.newest, recipes=stores.recipe_store)
    tree = step(
        "filter",
        dataset(AID, AID_V1),
        predicates=[
            {"kind": "category_match", "column": "financingRecipient", "values": ["country/KEN"]}
        ],
    )

    result = _run(stores, tree, roots)

    assert result.body()["warnings"] == _WARNED


def test_a_root_version_warns_by_the_code_whatever_its_message() -> None:
    def warning(message: str, code: str = "reporters_summed") -> WarningModel:
        return WarningModel(code=code, severity="warn", message=message)

    assert root_reporters_summed([warning("An earlier wording counting 4 publishers.")])
    assert not root_reporters_summed([warning("Some detail.", code="stat_vars_summed")])
    assert not root_reporters_summed([])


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
    warned = _WARNED if overlapping else []
    assert response.json()["warnings"] == warned
    assert client.get(path).json()["warnings"] == warned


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
    assert second.json()["warnings"] == _WARNED
    assert client.get(path).json()["warnings"] == _WARNED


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


def test_a_run_of_a_frame_a_client_published_first_gives_its_recipe_the_runs_warnings() -> None:
    """A client publishes the frame of a warned sum with its recipe before any run, and a
    posted recipe states no warnings. The next run of the sum stores its warning on that
    recipe, and a later client write of the recipe leaves it."""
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
    posted = {k: v for k, v in recipe.items() if k not in ("warnings", "left_out")}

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
    assert manifest["warnings"] == _WARNED
    assert (manifest["left_out"], manifest["left_out_complete"]) == ([], True)
    put = client.put(f"{frames}/recipe", json=posted, headers=_AUTH)
    assert put.status_code == 200, put.text
    assert client.get(derived).json()["warnings"] == _WARNED
