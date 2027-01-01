"""Recipe versioning and persistence through the retained frame publisher."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from dfo_apis.datasets.analysis.recipes.forms import recipe_hashes
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore, ReplayedFrame
from dfo_apis.datasets.doors.computed.publish import (
    PublishRecipeStoreMissing,
    build_publish_door,
    publish_frame,
)
from dfo_apis.datasets.models.recipe import Recipe
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.store_errors import classify_store_exception
from dfo_apis.datasets.versions.storage.version_lister import (
    LiveVersionLister,
)
from dfo_apis.datasets.versions.storage.version_store import (
    LiveVersionRecordWriter,
)
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.dataset_records.version_facts import FrameLineage
from dfo_data_tools.platform.web.doors import combine_classifiers
from tests.apis.datasets._deps_doubles import fake_deps_cell
from tests.apis.datasets._render_inputs import PREPARED_AT, SITE
from tests.apis.datasets._snapshot_doubles import make_client_for_door
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.stores.artifacts.conftest import FakeGCSClient

_SPEC_ID = "ops_abc123"
_CONTENT_VERSION = "ocv_abc123"
_OTHER_SPEC_ID = "ops_def456"
_OTHER_CONTENT_VERSION = "ocv_def456"
_NORMAL_FORM_HASH = "rnf_" + "a" * 32
_REPLAY_KEY = "rpk_" + "b" * 32
_PRINCIPAL = "publisher-principal"
_AUTH_HEADERS = {"x-dfo-principal": _PRINCIPAL}


def _recipe(**overrides: object) -> dict[str, object]:
    recipe: dict[str, object] = {
        "schema_version": 1,
        "normal_form_hash": _NORMAL_FORM_HASH,
        "replay_key": _REPLAY_KEY,
        "execution_identity": "engine-3|grammar-1.0.0|reduction-2",
        "tree": {"verb": "growth", "inputs": [{"root": 0}], "args": {"periods": 1}},
        "roots": [
            {
                "spec_id": "spec_a",
                "content_version": "cv_00000000000000000000000000abc123",
                "groupby": None,
            }
        ],
        "anchor": None,
    }
    recipe.update(overrides)
    return recipe


def _anchor(**overrides: object) -> dict[str, object]:
    anchor: dict[str, object] = {
        "period": "2024",
        "rule": "half1",
        "left_out": [{"root": 0, "coordinates": {"recipient": "country/KEN"}, "label": "Kenya"}],
    }
    anchor.update(overrides)
    return anchor


_ROWS: list[dict[str, object]] = [
    {
        "stat_var": "dcid:Exemplar",
        "time_period": "2020",
        "value": 1.0,
        "recipient": "country/KEN",
    }
]


def _publish_body(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "schema_version": 1,
        "spec_id": _SPEC_ID,
        "content_version": _CONTENT_VERSION,
        "role_keys": ["recipient"],
        "rows": _ROWS,
        "input_content_versions": ["cv_00000000000000000000000000abc123"],
    }
    body.update(overrides)
    return body


class _Deps:
    """Wires every store the publish and recipe doors use over one SQLite-backed store, `store`
    when given, with the recipe write fence `write_fence`."""

    def __init__(
        self, *, store: FakeVersionRecordDatasetStore | None = None, write_fence: bool = False
    ) -> None:
        self.store = store if store is not None else FakeVersionRecordDatasetStore()
        self.artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=self.store),
            client=FakeGCSClient(),
        )
        self.snapshot_reader = LiveSnapshotReader(store=self.store, facts_stamp=EVERY_FACTS_ROW)
        self.now = datetime(2026, 6, 1, tzinfo=UTC)
        self.version_writer = LiveVersionRecordWriter(store=self.store, now=lambda: self.now)
        self.recipe_store = LiveRecipeStore(store=self.store, write_fence=write_fence)
        self.version_lister = LiveVersionLister(store=self.store)

    def client(self, *, allowed_principals: frozenset[str] = frozenset({_PRINCIPAL})) -> TestClient:
        settings = DatasetsBuildSettings.from_env()
        door = build_publish_door(
            deps=fake_deps_cell(
                settings=settings,
                artifact_store=self.artifact_store,
                snapshot_reader=self.snapshot_reader,
                version_writer=self.version_writer,
                recipe_store=self.recipe_store,
                version_lister=self.version_lister,
            ),
            settings=settings,
            allowed_principals=allowed_principals,
        )
        return make_client_for_door(
            replace(
                door,
                classify=combine_classifiers(classify_store_exception, door.classify),
            )
        )

    def publish(self, client: TestClient, **overrides: object):
        return client.post(
            "/api/datasets/frames/publish", json=_publish_body(**overrides), headers=_AUTH_HEADERS
        )

    def stored_recipe(self, spec_id: str = _SPEC_ID, content_version: str = _CONTENT_VERSION):
        record = self.recipe_store.read_recipe(spec_id=spec_id, content_version=content_version)
        return None if record is None else dict(record.body)


@pytest.fixture
def deps() -> _Deps:
    return _Deps()


def test_publish_with_a_recipe_stores_it_outside_the_version_facts(deps: _Deps) -> None:
    response = deps.publish(deps.client(), recipe=_canonical(anchor=_anchor()))

    assert response.status_code == 200, response.text
    assert response.json()["published"]["created"] is True
    assert deps.stored_recipe() == _canonical(anchor=_anchor())
    assert deps.recipe_store.read_replay(replay_key=_canonical_key()) == ReplayedFrame(
        spec_id=_SPEC_ID, content_version=_CONTENT_VERSION
    )
    stored = deps.snapshot_reader.read_version(_SPEC_ID, _CONTENT_VERSION)
    assert stored is not None
    assert stored.facts == FrameLineage(
        input_content_versions=["cv_00000000000000000000000000abc123"], continuations=[]
    )


def test_a_publish_whose_recipe_alone_names_a_withdrawn_version_is_refused(deps: _Deps) -> None:
    """The body lists a clean input, and the root of its recipe is the version taken down."""
    root = _canonical_root()["dataset"]
    with deps.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, withdrawn_at) "
            "VALUES (%s, 'operator', 'wrong', %s)",
            (root["content_version"], deps.now),
        )
    clean = "cv_" + "c" * 32
    assert root["content_version"] != clean

    response = deps.publish(deps.client(), recipe=_canonical(), input_content_versions=[clean])

    assert (response.status_code, response.json()["code"]) == (410, "snapshot_revoked")
    assert deps.snapshot_reader.read_version(_SPEC_ID, _CONTENT_VERSION) is None
    assert deps.stored_recipe() is None


def test_a_republish_whose_new_recipe_names_a_withdrawn_version_is_refused(deps: _Deps) -> None:
    """The stored frame is clean, and the recipe it is given now has a root taken down."""
    clean = "cv_" + "c" * 32
    client = deps.client()
    assert deps.publish(client, input_content_versions=[clean]).status_code == 200
    with deps.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, withdrawn_at) "
            "VALUES (%s, 'operator', 'wrong', %s)",
            (_canonical_root()["dataset"]["content_version"], deps.now),
        )

    response = deps.publish(client, recipe=_canonical(), input_content_versions=[clean])

    assert (response.status_code, response.json()["code"]) == (410, "snapshot_revoked")
    assert deps.stored_recipe() is None
    assert deps.publish(client, input_content_versions=[clean]).status_code == 200


def test_republish_with_the_same_recipe_answers_as_a_republish(deps: _Deps) -> None:
    client = deps.client()
    deps.publish(client, recipe=_canonical())

    response = deps.publish(client, recipe=_canonical())

    assert response.status_code == 200, response.text
    assert response.json()["published"]["created"] is False
    assert deps.stored_recipe() == _canonical()


def test_republish_without_a_recipe_leaves_the_stored_recipe_in_place(deps: _Deps) -> None:
    client = deps.client()
    deps.publish(client, recipe=_canonical())

    response = deps.publish(client)

    assert response.status_code == 200, response.text
    assert response.json()["published"]["created"] is False
    assert deps.stored_recipe() == _canonical()


def test_republish_with_a_recipe_gives_one_to_a_frame_published_without(deps: _Deps) -> None:
    client = deps.client()
    assert deps.publish(client).status_code == 200
    assert deps.stored_recipe() is None

    response = deps.publish(client, recipe=_canonical())

    assert response.status_code == 200, response.text
    assert response.json()["published"]["created"] is False
    assert deps.stored_recipe() == _canonical()
    assert deps.recipe_store.read_replay(replay_key=_canonical_key()) is not None


def test_republish_with_a_different_normal_form_hash_refuses_and_keeps_the_first(
    deps: _Deps,
) -> None:
    client = deps.client()
    deps.publish(client, recipe=_canonical())

    response = deps.publish(client, recipe=_canonical(tree=_other_tree()))

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "publish_conflict"
    assert response.json()["constraint_id"] == "recipe_requires_matching_normal_form_hash"
    assert deps.stored_recipe() == _canonical()


def test_publish_with_a_recipe_and_no_recipe_store_refuses_before_any_write(deps: _Deps) -> None:
    with pytest.raises(PublishRecipeStoreMissing):
        publish_frame(
            spec_id=_SPEC_ID,
            content_version=_CONTENT_VERSION,
            role_keys=("recipient",),
            rows=_ROWS,
            input_content_versions=("cv_00000000000000000000000000abc123",),
            artifact_store=deps.artifact_store,
            snapshot_reader=deps.snapshot_reader,
            version_writer=deps.version_writer,
            recipe=Recipe.model_validate(_recipe()),
            site=SITE,
            prepared_at=PREPARED_AT,
        )

    assert deps.snapshot_reader.read_version(_SPEC_ID, _CONTENT_VERSION) is None


@pytest.mark.parametrize("version", [True, 1.0, 2.0, "2", 3])
def test_a_recipe_states_its_schema_version_as_the_integer_1_or_2(version: object) -> None:
    """A boolean or float would coerce to a version under `Literal[1, 2]`, so it is refused."""
    assert Recipe.model_validate(_recipe(schema_version=2)).schema_version == 2
    with pytest.raises(ValidationError) as refused:
        Recipe.model_validate(_recipe(schema_version=version))
    assert [error["loc"] for error in refused.value.errors()] == [("schema_version",)]


def _canonical(**overrides: object) -> dict[str, object]:
    """A recipe in the canonical form, stating schema version 2, under the hashes it gives:
    a sum over one root the runner recorded. `overrides` replace members before the hashes
    are taken."""
    dataset = {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "1" * 32}
    body: dict[str, object] = {
        "schema_version": 2,
        "execution_identity": "engine-3|grammar-1.0.0|reduction-2",
        "tree": {
            "op_spec": {
                "identity_version": 1,
                "verb": "aggregate",
                "frame_ref": dataset,
                "parameters": {"aggregation": "sum"},
            },
            "inputs": {"frame_ref": {"root": 0}},
        },
        "roots": [
            {
                "schema_version": 1,
                "frame": dataset,
                "dataset": dataset,
                "options": {"format": "parquet", "bundle": False, "layout": "frame"},
                "scope": {},
            }
        ],
        "anchor": None,
    }
    body.update(overrides)
    normal, key = recipe_hashes(body)
    return {**body, "normal_form_hash": normal, "replay_key": key}


def _canonical_root() -> dict[str, Any]:
    """The one root of `_canonical()`."""
    return cast("list[dict[str, Any]]", _canonical()["roots"])[0]


def _canonical_key() -> str:
    """The replay key of `_canonical()`."""
    return cast(str, _canonical()["replay_key"])


def _other_tree() -> dict[str, Any]:
    """The tree of `_canonical()` taking another aggregation, so another normal form."""
    tree = cast("dict[str, Any]", _canonical()["tree"])
    op_spec = {**tree["op_spec"], "parameters": {"aggregation": "mean"}}
    return {**tree, "op_spec": op_spec}


_ROUTE_OPTIONS = {"format": "parquet", "bundle": False, "layout": "frame"}


def _columns(*columns: str, schema_version: int = 1) -> dict[str, object]:
    """`_canonical()` stating `schema_version`, its root read with `columns` in that order. The
    store sorts them, so a body naming them out of order is written under other hashes than it
    was sent with."""
    options = {**_ROUTE_OPTIONS, "columns": list(columns)}
    return _canonical(
        schema_version=schema_version, roots=[{**_canonical_root(), "options": options}]
    )


def test_a_publish_answers_with_the_hashes_its_recipe_is_stored_under(deps: _Deps) -> None:
    """A version 1 recipe is stored under its canonical form's hashes, which the publish
    answers with, as the recipe route does; a publish carrying no recipe answers with none."""
    client = deps.client()
    sent = _columns("b", "a")

    response = deps.publish(client, recipe=sent)
    bare = deps.publish(client, spec_id=_OTHER_SPEC_ID, content_version=_OTHER_CONTENT_VERSION)

    assert response.status_code == 200, response.text
    stored = deps.recipe_store.read_recipe(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)
    assert stored is not None and stored.replay_key != sent["replay_key"]
    assert response.json()["recipe"] == {
        "normal_form_hash": stored.normal_form_hash,
        "replay_key": stored.replay_key,
    }
    assert bare.status_code == 200, bare.text
    assert bare.json()["recipe"] is None
