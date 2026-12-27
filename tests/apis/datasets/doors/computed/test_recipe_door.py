"""Tests recipes at the publish door and the recipe door's three routes.

One `FakeVersionRecordDatasetStore` backs the version writer, snapshot reader, recipe store, and
version lister, so the recipe SQL runs against the rows the publish door wrote. HTTP tests use
the whole Datasets surface, which also proves no other door's route answers a recipe path.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from dfo_apis.datasets.analysis.recipes.forms import recipe_hashes
from dfo_apis.datasets.analysis.recipes.replay_verdict import (
    Frozen,
    FrozenReason,
    Replayable,
    replay_verdict,
)
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore, ReplayedFrame
from dfo_apis.datasets.doors.computed.publish import PublishRecipeStoreMissing, publish_frame
from dfo_apis.datasets.doors.computed.publish_examples import (
    PUBLISH_BODY,
    PUBLISHED_CONTENT_VERSION,
    PUBLISHED_SPEC_ID,
)
from dfo_apis.datasets.doors.examples import RECIPE_BODY
from dfo_apis.datasets.models.recipe import MAX_RECIPE_BYTES, Recipe
from dfo_apis.datasets.versions.storage.version_lister import (
    LiveVersionLister,
)
from dfo_apis.datasets.versions.storage.version_store import (
    LiveVersionRecordWriter,
)
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    FrameLineage,
    LiveSnapshotReader,
)
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from tests._json_fields import json_fields
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._render_inputs import PREPARED_AT, SITE
from tests.apis.datasets._snapshot_doubles import FakeSpecReader
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.stores.artifacts.conftest import FakeGCSClient

_SPEC_ID = "ops_abc123"
_CONTENT_VERSION = "ocv_abc123"
_OTHER_SPEC_ID = "ops_def456"
_OTHER_CONTENT_VERSION = "ocv_def456"
_NORMAL_FORM_HASH = "rnf_" + "a" * 32
_REPLAY_KEY = "rpk_" + "b" * 32
_PRINCIPAL = "publisher-principal"
_AUTH_HEADERS = {"x-dfo-principal": _PRINCIPAL}

_RECIPE_PATH = f"/api/datasets/frames/{_SPEC_ID}/{_CONTENT_VERSION}/recipe"
_REPLAY_PATH = f"/api/datasets/recipes/replays/{_REPLAY_KEY}"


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
        return make_client(
            registry=LiveSpecRegistry(store=FakeDatasetStore()),
            spec_reader=FakeSpecReader(),
            reference_writer=FakeArtifactReferenceWriter(),
            artifact_store=self.artifact_store,
            snapshot_reader=self.snapshot_reader,
            version_writer=self.version_writer,
            recipe_store=self.recipe_store,
            version_lister=self.version_lister,
            publish_allowed_principals=allowed_principals,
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


@pytest.mark.parametrize(
    "stamp",
    [None, "e" * 64],
    ids=["root-without-enrichment-stamp", "root-with-enrichment-stamp"],
)
def test_put_recipe_is_idempotent_and_readable(deps: _Deps, stamp: str | None) -> None:
    client = deps.client()
    deps.publish(client)
    roots = None if stamp is None else [{**_canonical_root(), "enrichment_stamp": stamp}]
    sent = _canonical(anchor=_anchor(), **({} if roots is None else {"roots": roots}))

    first = client.put(_RECIPE_PATH, json=sent, headers=_AUTH_HEADERS)
    second = client.put(_RECIPE_PATH, json=sent, headers=_AUTH_HEADERS)
    read = client.get(_RECIPE_PATH, headers=_AUTH_HEADERS)
    replay = client.get(
        f"/api/datasets/recipes/replays/{sent['replay_key']}", headers=_AUTH_HEADERS
    )

    assert first.status_code == 200, first.text
    assert first.json() == {
        "spec_id": _SPEC_ID,
        "content_version": _CONTENT_VERSION,
        "created": True,
        "normal_form_hash": sent["normal_form_hash"],
        "replay_key": sent["replay_key"],
    }
    assert second.status_code == 200, second.text
    assert second.json() == {**first.json(), "created": False}
    assert read.status_code == 200, read.text
    assert read.json() == sent
    assert deps.stored_recipe() == sent
    assert replay.status_code == 200, replay.text
    assert replay.json() == {"spec_id": _SPEC_ID, "content_version": _CONTENT_VERSION}


@pytest.mark.parametrize("version", [True, 1.0, 2.0, "2", 3])
def test_a_recipe_states_its_schema_version_as_the_integer_1_or_2(version: object) -> None:
    """A boolean or float would coerce to a version under `Literal[1, 2]`, so it is refused."""
    assert Recipe.model_validate(_recipe(schema_version=2)).schema_version == 2
    with pytest.raises(ValidationError) as refused:
        Recipe.model_validate(_recipe(schema_version=version))
    assert [error["loc"] for error in refused.value.errors()] == [("schema_version",)]


def test_a_left_out_series_validates_with_and_without_a_label(deps: _Deps) -> None:
    client = deps.client()
    deps.publish(client)
    labelled = {"root": 0, "coordinates": {"recipient": "country/KEN"}, "label": "Kenya"}
    unlabelled = {"root": 1, "coordinates": {"recipient": "country/UGA"}}

    written = client.put(
        _RECIPE_PATH,
        json=_canonical(anchor=_anchor(left_out=[labelled, unlabelled])),
        headers=_AUTH_HEADERS,
    )
    read = client.get(_RECIPE_PATH, headers=_AUTH_HEADERS)

    assert written.status_code == 200, written.text
    assert read.status_code == 200, read.text
    # An absent label reads back as null, and the rest of each entry as sent.
    assert read.json()["anchor"]["left_out"] == [labelled, {**unlabelled, "label": None}]


@pytest.mark.parametrize(
    ("other_tree", "constraint_id"),
    [
        # Another tree moves the normal form, and the replay key with it.
        (True, "recipe_requires_matching_normal_form_hash"),
        # Another execution identity moves the replay key alone.
        (False, "recipe_requires_matching_replay_key"),
    ],
    ids=["normal_form_hash", "replay_key"],
)
def test_put_recipe_with_a_different_identity_field_is_a_conflict(
    deps: _Deps, other_tree: bool, constraint_id: str
) -> None:
    client = deps.client()
    deps.publish(client, recipe=_canonical())
    sent = (
        _canonical(tree=_other_tree())
        if other_tree
        else _canonical(execution_identity="engine-4|grammar-1.0.0|reduction-2")
    )

    response = client.put(_RECIPE_PATH, json=sent, headers=_AUTH_HEADERS)

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "publish_conflict"
    assert response.json()["constraint_id"] == constraint_id
    assert deps.stored_recipe() == _canonical()


def test_put_recipe_keeps_the_first_body_when_only_opaque_fields_differ(deps: _Deps) -> None:
    client = deps.client()
    deps.publish(client, recipe=_canonical())

    response = client.put(_RECIPE_PATH, json=_canonical(anchor=_anchor()), headers=_AUTH_HEADERS)

    assert response.status_code == 200, response.text
    assert response.json()["created"] is False
    assert deps.stored_recipe() == _canonical()


def test_put_recipe_for_an_unpublished_frame_is_not_found_and_stores_nothing(deps: _Deps) -> None:
    response = deps.client().put(_RECIPE_PATH, json=_canonical(), headers=_AUTH_HEADERS)

    assert response.status_code == 404, response.text
    assert response.json()["code"] == "snapshot_not_found"
    assert deps.stored_recipe() is None
    assert deps.recipe_store.read_replay(replay_key=_canonical_key()) is None


def test_a_second_frame_under_a_held_replay_key_is_refused(deps: _Deps) -> None:
    client = deps.client()
    deps.publish(client, recipe=_canonical())
    other = deps.publish(client, spec_id=_OTHER_SPEC_ID, content_version=_OTHER_CONTENT_VERSION)
    assert other.status_code == 200, other.text

    response = client.put(
        f"/api/datasets/frames/{_OTHER_SPEC_ID}/{_OTHER_CONTENT_VERSION}/recipe",
        json=_canonical(),
        headers=_AUTH_HEADERS,
    )

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "publish_conflict"
    assert response.json()["constraint_id"] == "replay_key_requires_one_frame"
    assert deps.stored_recipe(_OTHER_SPEC_ID, _OTHER_CONTENT_VERSION) is None
    assert deps.recipe_store.read_replay(replay_key=_canonical_key()) == ReplayedFrame(
        spec_id=_SPEC_ID, content_version=_CONTENT_VERSION
    )


def test_a_version_1_recipe_whose_key_a_version_2_twin_holds_is_stored_retired(
    deps: _Deps,
) -> None:
    """A version 1 recipe whose canonical replay key a version 2 row of the same recipe holds
    is stored retired beside it, as the sweep retires such a row: the key still names the
    twin's frame, and the second frame reads its recipe by its pair."""
    client = deps.client()
    deps.publish(client, recipe=_canonical())
    other = deps.publish(client, spec_id=_OTHER_SPEC_ID, content_version=_OTHER_CONTENT_VERSION)
    assert other.status_code == 200, other.text

    response = client.put(
        f"/api/datasets/frames/{_OTHER_SPEC_ID}/{_OTHER_CONTENT_VERSION}/recipe",
        json=_canonical(schema_version=1),
        headers=_AUTH_HEADERS,
    )

    assert response.status_code == 200, response.text
    assert response.json()["created"] is True
    assert deps.stored_recipe(_OTHER_SPEC_ID, _OTHER_CONTENT_VERSION) == _canonical()
    assert deps.recipe_store.read_replay(replay_key=_canonical_key()) == ReplayedFrame(
        spec_id=_SPEC_ID, content_version=_CONTENT_VERSION
    )
    with deps.store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT superseded_at FROM datasets.frame_recipe "
            "WHERE subject_id = %s AND content_version = %s",
            (_OTHER_SPEC_ID, _OTHER_CONTENT_VERSION),
        )
    assert row is not None and row["superseded_at"] is not None


def test_recipe_and_replay_reads_are_not_found_when_nothing_is_stored(deps: _Deps) -> None:
    client = deps.client()
    deps.publish(client)

    recipe = client.get(_RECIPE_PATH, headers=_AUTH_HEADERS)
    replay = client.get(_REPLAY_PATH, headers=_AUTH_HEADERS)

    assert recipe.status_code == 404, recipe.text
    assert recipe.json()["code"] == "recipe_not_found"
    assert replay.status_code == 404, replay.text
    assert replay.json()["code"] == "recipe_not_found"


_GUARDED_REQUESTS = [
    ("PUT", _RECIPE_PATH),
    ("GET", _RECIPE_PATH),
    ("GET", _REPLAY_PATH),
]


@pytest.mark.parametrize(("method", "path"), _GUARDED_REQUESTS)
@pytest.mark.parametrize(
    "headers",
    [
        [],
        [("x-dfo-principal", "some-other-caller")],
        [("x-dfo-principal", _PRINCIPAL), ("x-dfo-principal", "some-other-caller")],
    ],
    ids=["no-principal", "unlisted-principal", "two-principals"],
)
def test_recipe_routes_refuse_a_caller_the_publish_door_refuses(
    deps: _Deps, method: str, path: str, headers: list[tuple[str, str]]
) -> None:
    client = deps.client()
    deps.publish(client, recipe=_canonical())
    # A body the route would refuse as invalid: the caller check comes first.
    body = {"not": "a recipe"} if method == "PUT" else None

    response = client.request(method, path, json=body, headers=headers)

    assert response.status_code == 403, response.text
    assert response.json()["code"] == "publish_not_permitted"


@pytest.mark.parametrize(("method", "path"), _GUARDED_REQUESTS)
def test_recipe_routes_refuse_everyone_when_no_principal_is_configured(
    deps: _Deps, method: str, path: str
) -> None:
    client = deps.client(allowed_principals=frozenset())

    response = client.request(
        method, path, json=_recipe() if method == "PUT" else None, headers=_AUTH_HEADERS
    )

    assert response.status_code == 403, response.text
    assert response.json()["code"] == "publish_not_permitted"


@pytest.mark.parametrize(
    "recipe",
    [
        _recipe(extra_field=1),
        _recipe(normal_form_hash="rnf_short"),
        _recipe(replay_key="rnf_" + "b" * 32),
        _recipe(execution_identity=""),
        _recipe(tree=["not", "an", "object"]),
        _recipe(roots={"not": "a list"}),
        _recipe(anchor=_anchor(rule="newest")),
        _recipe(anchor=_anchor(extra_field=1)),
        _recipe(anchor=_anchor(left_out=[{"root": 0, "label": "Kenya"}])),
        _recipe(anchor=_anchor(left_out=[{"root": 0, "coordinates": {}, "label": ""}])),
        _recipe(anchor=_anchor(left_out=[{"root": -1, "coordinates": {}, "label": "Kenya"}])),
        _recipe(anchor=_anchor(left_out=[{"root": 0, "coordinates": {"r": 1}, "label": "K"}])),
        _recipe(anchor=_anchor(left_out=[{"root": 0, "coordinates": {}, "label": "Kenya"}])),
        _recipe(
            anchor=_anchor(
                left_out=[{"root": 0, "coordinates": {"unit": "USD", "provenance": "src_oecd"}}]
            )
        ),
        {key: value for key, value in _recipe().items() if key != "tree"},
        # Warnings are the computing run's output, so a posted one is a forgery.
        _recipe(
            warnings=[
                {"code": "reporters_summed", "severity": "warn", "message": "Several added up."}
            ]
        ),
        # So are the series a run's steps dropped.
        _recipe(left_out={"series": [], "complete": True}),
    ],
    ids=[
        "extra-top-level-field",
        "normal-form-hash-pattern",
        "replay-key-prefix",
        "empty-execution-identity",
        "tree-not-an-object",
        "roots-not-a-list",
        "anchor-rule",
        "anchor-extra-field",
        "left-out-missing-coordinates",
        "left-out-empty-label",
        "left-out-negative-root",
        "left-out-coordinate-not-a-string",
        "left-out-empty-coordinates",
        "left-out-coordinates-name-no-series",
        "missing-tree",
        "posted-warnings",
        "posted-left-out",
    ],
)
def test_an_invalid_recipe_is_refused_on_both_write_routes(
    deps: _Deps, recipe: dict[str, object]
) -> None:
    client = deps.client()
    deps.publish(client)

    put = client.put(_RECIPE_PATH, json=recipe, headers=_AUTH_HEADERS)
    published = deps.publish(client, recipe=recipe)

    assert (put.status_code, put.json()["code"]) == (400, "request_invalid"), put.text
    assert (published.status_code, published.json()["code"]) == (400, "request_invalid")
    assert deps.stored_recipe() is None


def test_an_unsupported_recipe_schema_version_is_refused_on_both_write_routes(deps: _Deps) -> None:
    client = deps.client()
    deps.publish(client)

    put = client.put(_RECIPE_PATH, json=_recipe(schema_version=3), headers=_AUTH_HEADERS)
    published = deps.publish(client, recipe=_recipe(schema_version=3))

    # The platform answers a body's own top-level `schema_version` with its own code.
    assert (put.status_code, put.json()["code"]) == (422, "unsupported_schema_version")
    assert (published.status_code, published.json()["code"]) == (400, "request_invalid")
    assert deps.stored_recipe() is None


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


def _malformed(*, options: object = None, root: int = 0) -> dict[str, object]:
    """`_canonical()` with its one root's `options`, or the index its tree's root names,
    replaced after the hashes are taken, so the body is no recipe the hashes can read."""
    body = _canonical()
    tree = cast("dict[str, Any]", body["tree"])
    roots = cast("list[dict[str, Any]]", body["roots"])
    return {
        **body,
        "tree": {**tree, "inputs": {"frame_ref": {"root": root}}},
        "roots": [{**roots[0], "options": roots[0]["options"] if options is None else options}],
    }


@pytest.mark.parametrize(
    ("body", "faults"),
    [
        (_recipe(schema_version=2), ["tree_not_canonical", "root_options_not_canonical"]),
        (
            {**_canonical(), "replay_key": "rpk_" + "0" * 32},
            ["hashes_not_reproduced"],
        ),
        (
            _canonical(
                roots=[
                    {
                        **_canonical()["roots"][0],  # ty: ignore[not-subscriptable]
                        "options": {
                            "format": "parquet",
                            "bundle": False,
                            "layout": "frame",
                            "columns": ["b", "a"],
                        },
                    }
                ]
            ),
            ["root_options_not_canonical"],
        ),
        (
            _malformed(options={**_ROUTE_OPTIONS, "columns": 5}),
            ["root_options_not_canonical", "hashes_not_reproduced"],
        ),
        (
            _malformed(options={**_ROUTE_OPTIONS, "groupby": {"by": ["a", 1], "sum": "value"}}),
            ["root_options_not_canonical", "hashes_not_reproduced"],
        ),
        (
            _malformed(root=3),
            ["tree_not_canonical", "hashes_not_reproduced"],
        ),
    ],
    ids=[
        "opaque",
        "other-hashes",
        "unsorted-columns",
        "columns-not-a-list",
        "groupby-by-mixed-types",
        "root-index-out-of-range",
    ],
)
def test_a_schema_version_2_recipe_outside_the_canonical_form_is_refused(
    deps: _Deps, body: dict[str, object], faults: list[str]
) -> None:
    """A publish carrying such a recipe is refused before it writes anything, so no version or
    file is left behind; a PUT onto a published frame is refused the same way."""
    client = deps.client()

    published = deps.publish(client, recipe=body)

    with deps.store.transaction() as tx:
        written = {
            table: tx.fetch_one(f"SELECT COUNT(*) AS n FROM datasets.{table}", ())
            for table in ("version_record", "artifact_inventory", "artifact_location")
        }
    assert {table: row and row["n"] for table, row in written.items()} == dict.fromkeys(written, 0)
    deps.publish(client)
    put = client.put(_RECIPE_PATH, json=body, headers=_AUTH_HEADERS)

    for response in (put, published):
        assert (response.status_code, response.json()["code"]) == (400, "request_invalid")
        assert all(fault in response.json()["detail"] for fault in faults), response.text
    assert deps.stored_recipe() is None


def test_a_version_2_recipe_whose_op_spec_this_build_cannot_parse_is_stored_and_frozen(
    deps: _Deps,
) -> None:
    """The canonical form leaves op-specs to the engine, so a publish and an idempotent PUT
    store a version 2 recipe whose verb this build does not parse, and its verdict freezes it
    (`body_unreadable`), so no run expands it."""
    tree = cast("dict[str, Any]", _canonical()["tree"])
    body = _canonical(tree={**tree, "op_spec": {**tree["op_spec"], "verb": "median"}})
    client = deps.client()

    published = deps.publish(client, recipe=body)
    put = client.put(_RECIPE_PATH, json=body, headers=_AUTH_HEADERS)

    assert (published.status_code, put.status_code) == (200, 200), (published.text, put.text)
    assert deps.stored_recipe() == body
    assert replay_verdict(body) == Frozen(FrozenReason.BODY_UNREADABLE)


@pytest.mark.parametrize("version", [1, 2])
def test_a_canonical_recipe_is_stored_at_version_2_whatever_version_it_states(
    deps: _Deps, version: int
) -> None:
    """A canonical recipe stated at version 1 is stored at 2, as `normalise-recipes` would
    write it, under the same hashes."""
    client = deps.client()
    deps.publish(client)
    body = _canonical(schema_version=version)

    put = client.put(_RECIPE_PATH, json=body, headers=_AUTH_HEADERS)

    assert put.status_code == 200, put.text
    assert client.get(_RECIPE_PATH, headers=_AUTH_HEADERS).json()["schema_version"] == 2
    assert deps.stored_recipe() == _canonical()


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        pytest.param(
            _recipe(
                tree={"any": [1, 2.5, None, True, {"nested": {"deeper": ["x"]}}], "key": "kept"},
                roots=["a string", 7, {"spec_id": "spec_a"}, [1, 2]],
            ),
            "unreproducible",
            id="opaque",
        ),
        pytest.param(
            {**_canonical(schema_version=1), "replay_key": "rpk_" + "0" * 32},
            "unreproducible",
            id="other-hashes",
        ),
        pytest.param(
            _canonical(
                schema_version=1,
                roots=[{**_canonical_root(), "scope": {"entities": {"observationAbout": ["a"]}}}],
            ),
            "scope_unverified",
            id="scoped-root",
        ),
    ],
)
def test_a_version_1_recipe_the_sweep_cannot_bring_to_version_2_is_stored_at_version_1_and_logged(
    deps: _Deps, body: dict[str, object], reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A version 1 recipe the sweep would leave at version 1 is stored as sent by the recipe
    route and by a publish, each logging one `datasets_recipe_stored_unnormalised` line."""
    client = deps.client()
    # A replay key names one frame, so the recipe route writes into a second store.
    put_deps = _Deps()
    put_client = put_deps.client()

    with caplog.at_level("WARNING"):
        published = deps.publish(client, recipe=body)
        put_deps.publish(put_client)
        put = put_client.put(_RECIPE_PATH, json=body, headers=_AUTH_HEADERS)

    assert (published.status_code, put.status_code) == (200, 200), (published.text, put.text)
    for stores in (deps, put_deps):
        stored = stores.stored_recipe()
        assert stored is not None and stored["schema_version"] == 1
    logged = json_fields(caplog, "event")
    assert [(line["event"], line["spec_id"], line["route"], line["reason"]) for line in logged] == [
        ("datasets_recipe_stored_unnormalised", _SPEC_ID, route, reason)
        for route in ("publish", "recipe")
    ]
    assert all(reason in line["reasons"] for line in logged)


@pytest.mark.parametrize("route", ["publish", "recipe"])
@pytest.mark.parametrize(
    ("body", "reason"),
    [
        pytest.param(
            {**_canonical(schema_version=1), "replay_key": "rpk_" + "0" * 32},
            "unreproducible",
            id="other-hashes",
        ),
        pytest.param(
            _canonical(
                schema_version=1,
                roots=[{**_canonical_root(), "scope": {"entities": {"observationAbout": ["a"]}}}],
            ),
            "scope_unverified",
            id="scoped-root",
        ),
    ],
)
def test_a_fenced_write_of_a_version_1_recipe_the_rewrite_cannot_bring_to_version_2_is_refused(
    body: dict[str, object], reason: str, route: str
) -> None:
    """With the write fence on, a version 1 recipe the rewrite would leave at version 1 is
    refused `request_invalid` naming its reason, and neither the recipe nor a published frame
    is written. A refused publish has stored its canonical frame and frame file, and leaves
    both inventoried, so the sweep counts them."""
    deps = _Deps(write_fence=True)
    client = deps.client()
    if route == "recipe":
        deps.publish(client)

    response = _write(deps, client, route, body)

    assert (response.status_code, response.json()["code"]) == (400, "request_invalid")
    assert reason in response.json()["detail"], response.text
    assert deps.stored_recipe() is None
    published = deps.snapshot_reader.read_version(_SPEC_ID, _CONTENT_VERSION)
    assert (published is None) is (route == "publish")
    with deps.store.transaction() as tx:
        inventoried = tx.fetch_one("SELECT COUNT(*) AS n FROM datasets.artifact_inventory", ())
    assert inventoried is not None and inventoried["n"] == 2


@pytest.mark.parametrize("route", ["publish", "recipe"])
@pytest.mark.parametrize("fence", [False, True])
def test_a_version_1_recipe_the_rewrite_brings_to_version_2_is_stored_whatever_the_fence(
    fence: bool, route: str
) -> None:
    deps = _Deps(write_fence=fence)
    client = deps.client()
    if route == "recipe":
        deps.publish(client)

    response = _write(deps, client, route, _columns("b", "a"))

    assert response.status_code == 200, response.text
    stored = deps.stored_recipe()
    assert stored is not None and stored["schema_version"] == 2


def test_the_openapi_recipe_example_is_stored_canonical_and_replayable_under_the_fence() -> None:
    """The recipe PUT's examples, sent after the publish example, store the recipe as sent, at
    version 2, with the write fence on, and the stored recipe is one a run computes again."""
    deps = _Deps(write_fence=True)
    client = deps.client()
    spec_id = cast(str, PUBLISHED_SPEC_ID["example"]["value"])
    content_version = cast(str, PUBLISHED_CONTENT_VERSION["example"]["value"])
    recipe = RECIPE_BODY["example"]["value"]
    published = client.post(
        "/api/datasets/frames/publish", json=PUBLISH_BODY["example"]["value"], headers=_AUTH_HEADERS
    )

    put = client.put(
        f"/api/datasets/frames/{spec_id}/{content_version}/recipe",
        json=recipe,
        headers=_AUTH_HEADERS,
    )

    assert (published.status_code, put.status_code) == (200, 200), (published.text, put.text)
    assert put.json()["created"] is True
    stored = deps.stored_recipe(spec_id, content_version)
    assert stored is not None and stored["schema_version"] == 2
    assert (stored["normal_form_hash"], stored["replay_key"]) == recipe_hashes(stored)
    assert isinstance(replay_verdict(stored), Replayable)


def _recipe_of_compact_size(size: int) -> dict[str, object]:
    base = _recipe(tree={"pad": ""})
    padding = size - len(json.dumps(base, separators=(",", ":")).encode("utf-8"))
    return _recipe(tree={"pad": "x" * padding})


def test_a_recipe_at_the_size_cap_parses_and_one_byte_over_is_refused(deps: _Deps) -> None:
    Recipe.model_validate(_recipe_of_compact_size(MAX_RECIPE_BYTES))

    with pytest.raises(ValidationError):
        Recipe.model_validate(_recipe_of_compact_size(MAX_RECIPE_BYTES + 1))

    client = deps.client()
    deps.publish(client)
    response = client.put(
        _RECIPE_PATH, json=_recipe_of_compact_size(MAX_RECIPE_BYTES + 1), headers=_AUTH_HEADERS
    )
    assert response.status_code == 400, response.text
    assert response.json()["code"] == "request_invalid"
    assert deps.stored_recipe() is None


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("PUT", "/api/datasets/frames/spec_abc123/cv_00000000000000000000000000abc123/recipe"),
        ("GET", "/api/datasets/frames/ops_abc123/cv_00000000000000000000000000abc123/recipe"),
        ("GET", "/api/datasets/recipes/replays/not-a-replay-key"),
    ],
)
def test_recipe_routes_refuse_ids_outside_their_grammar(
    deps: _Deps, method: str, path: str
) -> None:
    response = deps.client().request(
        method, path, json=_recipe() if method == "PUT" else None, headers=_AUTH_HEADERS
    )

    assert response.status_code == 400, response.text
    assert response.json()["code"] == "request_invalid"


def _columns(*columns: str, schema_version: int = 1) -> dict[str, object]:
    """`_canonical()` stating `schema_version`, its root read with `columns` in that order. The
    store sorts them, so a body naming them out of order is written under other hashes than it
    was sent with."""
    options = {**_ROUTE_OPTIONS, "columns": list(columns)}
    return _canonical(
        schema_version=schema_version, roots=[{**_canonical_root(), "options": options}]
    )


def _hold(deps: _Deps, body: dict[str, Any], pair: tuple[str, str]) -> None:
    """Store `body` under `pair` as written, under the hashes it states, as a row stored before
    writes were brought to the canonical form."""
    with deps.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
            "replay_key, recipe, recorded_at) VALUES (%s, %s, %s, %s, %s, %s)",
            (*pair, body["normal_form_hash"], body["replay_key"], body, deps.now),
        )


def _write(deps: _Deps, client: TestClient, route: str, body: dict[str, Any], **publish: str):
    """Send `body` through the recipe route or with a publish, to `publish`'s pair if given."""
    if route == "publish":
        return deps.publish(client, recipe=body, **publish)
    pair = (publish.get("spec_id", _SPEC_ID), publish.get("content_version", _CONTENT_VERSION))
    return client.put(
        f"/api/datasets/frames/{pair[0]}/{pair[1]}/recipe", json=body, headers=_AUTH_HEADERS
    )


@pytest.mark.parametrize("route", ["publish", "recipe"])
def test_a_repeat_write_of_the_version_1_recipe_a_pair_holds_succeeds(
    deps: _Deps, route: str
) -> None:
    """A pair holding a version 1 row, as one stored before writes were brought to the
    canonical form or one the sweep leaves, takes a write of that same body as a repeat: the
    hashes it was sent under are the row's own, though its canonical form's are not."""
    client = deps.client()
    deps.publish(client)
    held = _columns("b", "a")
    _hold(deps, held, (_SPEC_ID, _CONTENT_VERSION))

    response = _write(deps, client, route, held)

    assert response.status_code == 200, response.text
    assert deps.stored_recipe() == held
    hashes = {"normal_form_hash": held["normal_form_hash"], "replay_key": held["replay_key"]}
    if route == "recipe":
        assert response.json() == {
            "spec_id": _SPEC_ID,
            "content_version": _CONTENT_VERSION,
            "created": False,
            **hashes,
        }
    else:
        assert response.json()["recipe"] == hashes


@pytest.mark.parametrize("route", ["publish", "recipe"])
def test_a_version_1_recipe_whose_key_a_canonical_version_1_row_holds_is_stored_retired(
    deps: _Deps, route: str
) -> None:
    """A version 1 row already in the canonical form, stored before the sweep stated it at 2,
    is the same recipe as a version 1 write the store brings to its hashes, so the write is
    stored retired beside it as beside a version 2 twin."""
    client = deps.client()
    deps.publish(client)
    holder = _columns("a", "b")
    _hold(deps, holder, (_SPEC_ID, _CONTENT_VERSION))
    other = {"spec_id": _OTHER_SPEC_ID, "content_version": _OTHER_CONTENT_VERSION}
    assert deps.publish(client, **other).status_code == 200

    response = _write(deps, client, route, _columns("b", "a"), **other)

    assert response.status_code == 200, response.text
    stored = deps.recipe_store.read_recipe(
        spec_id=_OTHER_SPEC_ID, content_version=_OTHER_CONTENT_VERSION
    )
    assert stored is not None
    assert (stored.normal_form_hash, stored.replay_key) == (
        holder["normal_form_hash"],
        holder["replay_key"],
    )
    assert deps.recipe_store.read_replay(replay_key=cast(str, holder["replay_key"])) == (
        ReplayedFrame(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)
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


@pytest.mark.parametrize("route", ["publish", "recipe"])
def test_a_version_1_recipe_whose_root_version_holds_no_facts_is_stored_at_version_1(
    deps: _Deps, route: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A root version row holding no facts cannot say its roles, so a root naming the legacy
    `kind` column keeps it and the recipe is stored as sent, as the sweep leaves such a row."""
    dataset = _canonical_root()["dataset"]
    with deps.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, %s, %s)",
            (dataset["spec_id"], dataset["content_version"], {"revision": "first"}, deps.now),
        )
    client = deps.client()
    deps.publish(client)
    sent = _columns("kind")

    with caplog.at_level("WARNING"):
        response = _write(deps, client, route, sent)

    assert response.status_code == 200, response.text
    assert deps.stored_recipe() == sent
    (logged,) = json_fields(caplog, "event")
    assert (logged["event"], logged["reason"]) == (
        "datasets_recipe_stored_unnormalised",
        "root_unresolved",
    )
