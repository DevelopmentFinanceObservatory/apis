"""One source tree's side of `scripts/rollback_rehearsal.py`.

The rehearsal runs this file with the tree's own interpreter, from the tree's root, with the
stores' runtime settings in the environment:

    python -B agent.py release <dir>
    python -B agent.py smoke <state.json> <tree>
    python -B agent.py seed-v2
    python -B agent.py queue-v2-job
    python -B agent.py v2-state

`release` publishes the graph release the tree's test support builds; the rehearsal builds it
once, with the previous tree, and every smoke serves it.

`smoke` serves the historical requests in `REQUESTS` on images that still contain those
routes. A stripped image serves native service health and the private share routes, which
write and read its share. Both use the deployed surfaces' lifespans and the worker app's run
route.

The worker operation is a v1 move facts sweep row, which serves no version, inserted by SQL
because only a tree with the v1 runner has a store that writes one. A tree with that runner
claims each row another round left pending with its own `OperationStore.claim`, finishes it with
`OperationStore.finish`, as a sweep that selects no file ends, then does the same with a row of
its own and leaves one more pending for the next tree. A tree without the runner takes the
delivery of each pending row with a 200 and leaves the row as it was, for an older image to
finish, and writes no row, since nothing in it creates one. Every tree then reads each row back,
reads every share another tree wrote, writes its own share, and records all of them in
`<state.json>`. It prints one JSON object of counts and failures and exits 1 on any failure or
5xx. Every graph and model read is unreachable (`SEARCH_GRAPH_BASE` names an `.invalid` host),
so a request that needed one shows as a failure.

`seed-v2` runs in the head tree with the v2 settings on and writes one row of each kind the
state check of `migrate verify-compatible` names, through the head's own stores where it has
one, and prints the count per table.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Any

sys.path.insert(0, os.getcwd())

SURFACES = ("datasets", "presentation")
CLIENT = "192.0.2.10"
"""The documentation address every smoke request comes from."""
WORKER_URL = "https://worker.rehearsal.invalid"
WORKER_INVOKER = "invoker@rehearsal.invalid"
SHARE_BODY = {
    "kind": "search",
    "latest": False,
    "cards": [],
    "title": "Rollback rehearsal",
    "payload": {"query": "rollback rehearsal", "parts": []},
}
REQUESTS = (
    ("GET", "/api/datasets/healthz", 200),
    ("GET", "/api/datasets/capabilities", 200),
    ("GET", "/api/presentation/healthz", 200),
    ("GET", "/api/presentation/capabilities", 200),
)
"""Requests answered from settings and code alone, with the status each tree must give."""

_PUBLIC_SHARE = "/api/presentation/shares"
_SHARE_IMPORT = _PUBLIC_SHARE + "/{share_id}/import"
"""The one public share route an earlier stripped image still mounts."""
_PRIVATE_SHARE = "/internal/presentation/shares"
_SHARE_PRINCIPAL = "rehearsal-shares"
"""The shared secret of the share routes on an earlier stripped image."""
_LEGACY_ROUTES_MODULE = "dfo_apis.datasets.doors.meta"
_V1_RUNNER_MODULE = "dfo_apis.datasets.doors.worker.runner"


def service_accounts() -> ModuleType:
    """The rehearsing checkout's test accounts, by path, since another tree can lack them."""
    path = Path(__file__).resolve().parents[2] / "tests" / "service_accounts.py"
    spec = spec_from_file_location("rehearsal_service_accounts", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"{path} does not load")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def share_proof() -> dict[str, str]:
    """The headers that open the private share routes of a stripped image: the test account's
    token, and the secret an earlier one reads."""
    return {**service_accounts().service_headers("refresh"), "x-dfo-principal": _SHARE_PRINCIPAL}


def is_stripped_image() -> bool:
    """Select the smoke from the image's modules, before any HTTP request."""
    return find_spec(_LEGACY_ROUTES_MODULE) is None


def runs_v1_operations() -> bool:
    """Whether the image's worker still runs the operations v1 queued."""
    return find_spec(_V1_RUNNER_MODULE) is not None


def _check_stripped_surfaces(surfaces: list[Any]) -> None:
    routes = {
        (method, route.path)
        for surface in surfaces
        for route in surface.router.routes
        for method in getattr(route, "methods", ())
    }
    retired = {(method, path) for method, path, _ in REQUESTS} | {("POST", _PUBLIC_SHARE)}
    present = retired & routes
    present.update(
        (method, path)
        for method, path in routes
        if path.startswith("/api/datasets/operations")
        or (path.startswith(_PUBLIC_SHARE + "/") and path != _SHARE_IMPORT)
    )
    if present:
        raise SystemExit(f"stripped surfaces still mount {sorted(present)}")


def _response_object(response: Any) -> dict[str, Any]:
    """A positive smoke can only be proved by an object of the expected wire shape."""
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


@contextlib.contextmanager
def bound_inputs() -> Iterator[None]:
    """The tree's fake origin catalogue and the graph release `GRAPH_RELEASE_URI` names, bound
    as the tree's tests bind them."""
    import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service
    from dfo_data_tools.indexes.binding.release import bound_served_release
    from dfo_data_tools.release.serving.service import get_release_service
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
        fake_catalogue_service,
    )

    with contextlib.ExitStack() as stack:
        stack.enter_context(catalogue_service.singleton.poisoned_for_test(fake_catalogue_service()))
        stack.enter_context(bound_served_release(get_release_service()))
        yield


def build_release(directory: Path) -> int:
    """Publish the session release the tree's test support builds under `directory`."""
    from tests.data_tools.release.support import build_session_release

    build_session_release((directory / "releases").as_uri())
    print(json.dumps({"release": str(directory)}))
    return 0


@dataclass(frozen=True)
class OperationRow:
    id: str
    state: str
    submission_count: int


class OperationRows:
    """The v1 rows of `datasets.operation`, read and written by SQL, so a tree without the v1
    operation store has the same view of them as one with it."""

    def __init__(self) -> None:
        from dfo_apis.stores.database.provider import shared_pool
        from dfo_apis.stores.database.store import LiveDatasetStore

        self.store = LiveDatasetStore(connections=shared_pool())

    def create(self, stamp: str) -> str:
        """A pending move facts sweep under `stamp`."""
        operation_id = f"op_{stamp}"
        with self.store.transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.operation (id, request_identity, options, coverage_stamp, "
                "state, estimate_rows, estimate_requests, created_at, updated_at, submitted_at) "
                "VALUES (%s, %s, '{}', %s, 'pending', 0, 0, now(), now(), now())",
                (operation_id, {"sweep_move_facts": stamp}, stamp),
            )
        return operation_id

    def get(self, operation_id: str) -> OperationRow | None:
        with self.store.transaction() as tx:
            row = tx.fetch_one(
                "SELECT id, state, submission_count FROM datasets.operation WHERE id = %s",
                (operation_id,),
            )
        return None if row is None else OperationRow(**row)


def operation_rows() -> OperationRows:
    return OperationRows()


def finish_sweep(*, operation: Any, operation_store: Any, **_: Any) -> None:
    """The runner the v1 worker route calls: a sweep that selects no file finishes its row."""
    if operation_store.finish(operation.id, attempt=operation.attempt_count) is None:
        raise RuntimeError(f"operation {operation.id} left running before it finished")


def worker_client(rows: OperationRows) -> Any:
    from fastapi.testclient import TestClient

    from dfo_apis.datasets.doors.worker.app import build_worker_app
    from dfo_apis.datasets.doors.worker.oidc import FakeOidcVerifier

    if runs_v1_operations():
        from dfo_apis.datasets.serving.operations import store as operations

        stores = {
            "operation_store": operations.LiveOperationStore(store=rows.store),
            "run_in_thread": finish_sweep,
        }
    else:
        from dfo_apis.datasets.serving.operations.jobs import LiveJobStore

        stores = {"job_store": LiveJobStore(store=rows.store), "build_services": object()}
    app = build_worker_app(
        deps=object(),  # type: ignore[arg-type]  # no operation here reads a dependency
        oidc_verifier=FakeOidcVerifier(),
        worker_url=WORKER_URL,
        worker_invoker_service_account=WORKER_INVOKER,
        **stores,
    )
    return TestClient(app, raise_server_exceptions=False)


def run_operation(worker: Any, rows: OperationRows, operation_id: str) -> dict[str, Any]:
    """Deliver `operation_id`'s task to the worker route and read the row back."""
    from dfo_apis.datasets.doors.worker.app import RUN_ROUTE_PATH

    before = rows.get(operation_id)
    response = worker.post(
        RUN_ROUTE_PATH.format(operation_id=operation_id),
        headers={"Authorization": "Bearer rehearsal"},
        json={"submission_count": before.submission_count if before else 0},
    )
    after = rows.get(operation_id)
    return {
        "id": operation_id,
        "status": response.status_code,
        "state": after.state if after else None,
    }


def offline_task_queue() -> None:
    """Give the Datasets lifespan the tree's own `FakeTaskClient` for its Cloud Tasks
    client, so a task it creates is recorded and never sent."""
    from importlib import import_module
    from importlib.util import find_spec

    from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient

    # The control revision may still build its task queue in the v1 route package.
    package = "execution" if find_spec("dfo_apis.datasets.execution") else "doors"
    deps = import_module(f"dfo_apis.datasets.{package}.deps")

    class RecordedTasks(FakeTaskClient):
        def close(self) -> None:
            pass

    if not callable(getattr(deps, "build_live_task_client", None)):
        raise SystemExit(f"{deps.__name__} has no build_live_task_client to replace")
    deps.build_live_task_client = lambda **_: RecordedTasks()  # type: ignore[assignment]


def deployed_client(*, stripped: bool = False) -> Any:
    """The deployed app's Datasets and Presentation surfaces, composed as `create_app` composes
    them. Search is left out: its lifespan warms the resolver and the model client, which
    reach the graph and Gemini."""
    from fastapi.testclient import TestClient

    from dfo_apis.app import deployed_surfaces
    from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
    from dfo_data_tools.platform.web.app import create_app

    offline_task_queue()
    if stripped:
        service_accounts().serve_local_accounts()
        os.environ["LIVE_REFRESH_PRINCIPAL"] = _SHARE_PRINCIPAL
    settings = DatasetsBuildSettings.from_env()
    link = None
    if stripped:
        from dfo_apis.app import datasets_link

        link = datasets_link()
        enabled = deployed_surfaces(datasets_settings=settings, datasets=link)
    else:
        enabled = deployed_surfaces(datasets_settings=settings)
    surfaces = [surface for surface in enabled if surface.name in SURFACES]
    if sorted(surface.name for surface in surfaces) != sorted(SURFACES):
        raise SystemExit(f"the app mounts {[s.name for s in surfaces]}, not {SURFACES}")
    if stripped:
        _check_stripped_surfaces(surfaces)
    app = create_app(surfaces, caller_settings=settings.caller, title="DFO APIs", version="1.0")
    if link is not None:
        from dfo_apis.datasets.admission.classes import install_class_admission
        from dfo_apis.v2.mount import RouteGroup, build_v2_app, mount_v2

        # The groups that serve health and stored shares.
        mount_v2(
            app,
            build_v2_app(
                (RouteGroup.SERVICE, RouteGroup.COMPONENTS),
                datasets_deps=link.cell,
            ),
        )
        install_class_admission(app)
    return TestClient(app, raise_server_exceptions=False)


def smoke(state_path: Path, tree: str) -> int:
    leaked = sorted(name for name in os.environ if name.startswith("DFO_V2"))
    if leaked:
        raise SystemExit(f"v2 settings reached the smoke: {leaked}")
    stripped = is_stripped_image()
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    state.setdefault("shares", [])
    state.setdefault("pending", [])
    state.setdefault("operations", [])
    state["round"] = state.get("round", 0) + 1
    failures: list[str] = []
    counts = {
        "requests": 0,
        "operations_polled": 0,
        "shares_written": 0,
        "shares_read": 0,
        "shares_of_other_trees": 0,
    }
    # A leg fails on a zero count, so a tree reports only the operation counts it can reach: a
    # tree with no v1 runner finishes none, and leaves one only where an older tree wrote it.
    finishes = runs_v1_operations()
    if finishes:
        counts["operations_finished"] = 0
    elif state["pending"]:
        counts["operations_left_pending"] = 0
    if not finishes and not state["operations"]:
        del counts["operations_polled"]

    def answered(method: str, path: str, status: int, expected: int) -> None:
        counts["requests"] += 1
        if status >= 500 or status != expected:
            failures.append(f"{method} {path} answered {status}, expected {expected}")

    with bound_inputs():
        rows = operation_rows()
        with worker_client(rows) as worker:
            for pending in list(state["pending"]):
                ran = run_operation(worker, rows, pending["id"])
                answered("POST", f"run {pending['id']}", ran["status"], 200)
                if ran["state"] != ("done" if finishes else "pending"):
                    failures.append(f"{tree} left {pending['from']}'s operation {ran}")
                elif finishes:
                    counts["operations_finished"] += 1
                else:
                    counts["operations_left_pending"] += 1
                if finishes:
                    state["pending"].remove(pending)
            if finishes:
                stamp = f"rehearsal-{tree}-{state['round']}"
                own = rows.create(f"{stamp}-own")
                ran = run_operation(worker, rows, own)
                answered("POST", f"run {own}", ran["status"], 200)
                if ran["state"] == "done":
                    counts["operations_finished"] += 1
                else:
                    failures.append(f"{tree}'s own operation ended {ran}")
                handoff = rows.create(f"{stamp}-handoff")
                state["pending"].append({"id": handoff, "from": tree})
                state["operations"] += [own, handoff]
        unfinished = {pending["id"] for pending in state["pending"]}

        with deployed_client(stripped=stripped) as client:
            proof = share_proof() if stripped else {}
            if stripped:
                from dfo_data_tools.assembler.core.write_token import (
                    SHARE_WRITE_TOKEN_PREFIX,
                    mint_write_token,
                )
                from dfo_data_tools.indexes.binding.release import current_release

                for method, path, _ in REQUESTS:
                    answered(method, path, client.request(method, path).status_code, 404)
                service = client.get("/v2")
                answered("GET", "/v2", service.status_code, 200)
                release = current_release().release_id
                if service.status_code == 200 and (
                    not release or _response_object(service).get("release") != release
                ):
                    failures.append("GET /v2 did not name the rehearsal release")

                for operation_id in state["operations"]:
                    row = rows.get(operation_id)
                    expected = "pending" if operation_id in unfinished else "done"
                    if row is not None and row.id == operation_id and row.state == expected:
                        counts["operations_polled"] += 1
                    else:
                        observed = row.state if row is not None else "missing"
                        failures.append(
                            f"operation {operation_id} is {observed}, expected {expected}"
                        )

                token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
                created = client.post(
                    _PRIVATE_SHARE,
                    json={**SHARE_BODY, "write_token": token},
                    headers={**proof, "X-Forwarded-For": CLIENT},
                )
                answered("POST", _PRIVATE_SHARE, created.status_code, 201)
                if created.status_code == 201:
                    body = _response_object(created)
                    if body.get("id") and body == {"id": body["id"], "write_token": token}:
                        state["shares"].append({"id": body["id"], "from": tree})
                        counts["shares_written"] += 1
                    else:
                        failures.append(f"POST {_PRIVATE_SHARE} did not confirm the share")
            else:
                for method, path, expected in REQUESTS:
                    answered(method, path, client.request(method, path).status_code, expected)
                for operation_id in state["operations"]:
                    # A sweep has a stored row, but no public caller can submit one.
                    path = f"/api/datasets/operations/{operation_id}"
                    polled = client.get(path)
                    answered("GET", path, polled.status_code, 404)
                    if (
                        polled.status_code == 404
                        and polled.json().get("code") == "operation_not_found"
                    ):
                        counts["operations_polled"] += 1
                    else:
                        failures.append(f"GET {path} answered {polled.text[:200]}")
                created = client.post(
                    _PUBLIC_SHARE, json=SHARE_BODY, headers={"X-Forwarded-For": CLIENT}
                )
                answered("POST", _PUBLIC_SHARE, created.status_code, 201)
                if created.status_code == 201:
                    share_id = created.json()["id"]
                    state["shares"].append({"id": share_id, "from": tree})
                    counts["shares_written"] += 1
            for share in state["shares"]:
                if stripped:
                    path = f"{_PRIVATE_SHARE}/{share['id']}"
                    read = client.get(path, headers=proof)
                else:
                    path = f"{_PUBLIC_SHARE}/{share['id']}"
                    read = client.get(path)
                answered("GET", path, read.status_code, 200)
                if read.status_code != 200:
                    continue
                body = _response_object(read) if stripped else read.json()
                if body.get("payload") != SHARE_BODY["payload"]:
                    failures.append(f"share {share['id']} read back another payload")
                elif stripped and (body.get("id"), body.get("kind"), body.get("mode")) != (
                    share["id"],
                    "search",
                    "snapshot",
                ):
                    failures.append(f"share {share['id']} read back another identity, kind or mode")
                else:
                    counts["shares_read"] += 1
                    counts["shares_of_other_trees"] += share["from"] != tree

    state_path.write_text(json.dumps(state, indent=1))
    print(json.dumps({"tree": tree, "counts": counts, "failures": failures}))
    return 1 if failures else 0


def seed_v2() -> int:
    """One row of each kind the state check names, written by the head with v2 settings on."""
    from datetime import UTC, datetime, timedelta

    from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
    from dfo_apis.presentation.store.provider import shared_pool as presentation_pool
    from dfo_apis.presentation.store.shares import LiveShareStore
    from dfo_apis.stores.database import v2_versions as v2
    from dfo_apis.stores.database.provider import shared_pool
    from dfo_apis.stores.database.store import LiveDatasetStore
    from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate

    now = datetime.now(UTC)
    dataset = "spec_" + "d" * 32
    version = "cv_" + "1" * 32
    component = "comp_" + "0" * 26
    left = "comp_" + "1" * 26
    store = LiveDatasetStore(connections=shared_pool())
    LiveJobStore(store=store).create_or_join(
        kind="build",
        dataset=dataset,
        mode="latest",
        build_rule="r1",
        estimate=Estimate(rows=1, requests=1),
        inline=False,
    )
    with store.transaction() as tx:
        # A finished job: a queued one also matches the precondition of 1003_v2_jobs.sql,
        # and the leg asserts the state codes alone.
        tx.execute(
            "UPDATE datasets.operation SET state = 'failed', refusal_code = 'internal_error' "
            "WHERE kind IS NOT NULL"
        )
        tx.execute(
            "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
            "identity_digest) VALUES (%s, '2', %s, '')",
            (dataset, b"{}"),
        )
        v2.insert_dataset(tx, dataset_id=dataset, identity_version="2")
        v2.insert_version(
            tx,
            v2.Version(
                version_id=version,
                dataset_id=dataset,
                built_at=now,
                read_at=now,
                release="rel-20261201-001",
                release_read_at=now,
                facts={"rows_sha256": "5e0d"},
                files={"csv": v2.RecordedFile(object_name="working/1.csv", bytes=1, sha256="ab")},
                expires_at=now + timedelta(days=30),
            ),
        )
        # A pin holds a stored file of a version record.
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, '{}', now())",
            (dataset, version),
        )
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) "
            "VALUES ('sha256:rehearsal', 1)"
        )
        tx.execute(
            "INSERT INTO datasets.artifact_reference (principal, artifact_digest, subject_id, "
            "content_version, reference_kind, created_at) "
            "VALUES (%s, 'sha256:rehearsal', %s, %s, 'pin', now())",
            ("account:rehearsal@proj.iam.gserviceaccount.com", dataset, version),
        )
        # The block a takedown of an earlier version of the dataset leaves.
        tx.execute(
            "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
            "VALUES (%s, %s, 'version_withdrawn', 'rehearsal')",
            (dataset, "cv_" + "e" * 32),
        )
        tx.execute(
            "INSERT INTO datasets.withheld_rows (version_id, stat_var, nodes, set_by) "
            "VALUES (%s, 'rehearsal', '{}', 'rehearsal')",
            ("cv_" + "e" * 32,),
        )
        # A takedown of the version, purged: 1017_v2_version_write.sql's precondition matches a
        # withdrawal with no purge row, and the leg asserts the state codes alone.
        tx.execute(
            "INSERT INTO datasets.version_revocation (subject_id, content_version, revoked_at) "
            "VALUES (%s, %s, now())",
            (dataset, version),
        )
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'rehearsal', 'rehearsal')",
            (version,),
        )
        tx.execute(
            "INSERT INTO datasets.withdrawal_purge (version_id, withdrawn_at, listed_at, "
            "verified_by) SELECT version_id, withdrawn_at, now(), 'rehearsal' "
            "FROM datasets.withdrawal"
        )
    presentation = LiveDatasetStore(connections=presentation_pool())
    with presentation.transaction() as tx:
        tx.execute(
            # A component an operator withdrew, mapped to a v1 card. The approval of
            # 1003_component_withdrawal.sql refuses it with `precondition_rows`, and that of
            # 1002_v2_component_map.sql allows it.
            "INSERT INTO presentation.v2_component (id, kind, published, current_revision, "
            "state_seq, withdrawn_at) VALUES (%s, 'chart', true, 1, 2, now())",
            (component,),
        )
        tx.execute(
            "INSERT INTO presentation.v2_component_revision (component_id, revision, "
            "editing_state) VALUES (%s, 1, '{}'::jsonb)",
            (component,),
        )
        tx.execute(
            "INSERT INTO presentation.component_write (intent_key, actor_key, batch_id, ordinal, "
            "attempt, component_id, base_seq, request, state, lease_until, result_revision) "
            "VALUES (%s, 'user:a', gen_random_uuid(), 0, 1, %s, 0, '{}'::jsonb, 'settled', "
            "now(), 1)",
            ("a" * 64, component),
        )
        tx.execute(
            "INSERT INTO presentation.component_subject (owner_kind, owner, state) "
            "VALUES ('user', 'a', 'deleted')"
        )
        tx.execute(
            # A component of that closed account, left to withdraw.
            "INSERT INTO presentation.v2_component (id, kind, published, current_revision, "
            "state_seq, owner_kind, owner) VALUES (%s, 'chart', true, 1, 1, 'user', 'a')",
            (left,),
        )
        tx.execute(
            "INSERT INTO presentation.v2_component_revision (component_id, revision, "
            "editing_state) VALUES (%s, 1, '{}'::jsonb)",
            (left,),
        )
        tx.execute(
            "INSERT INTO presentation.component_withdrawal (component_id, state_seq, cause, "
            "withdrawn_by, purge_tags, released_at) "
            "VALUES (%s, 2, 'admin:rehearsal', 'rehearsal', ARRAY[%s], now())",
            (component, component),
        )
        tx.execute(
            "INSERT INTO presentation.v2_component_map (old_id, comp_id, kind, legacy_revision) "
            "VALUES ('cmp_rehearsal', %s, 'component', 1)",
            (component,),
        )
    # A live share of a v2 answer, stored through the head's share store with the payload
    # `search_parts.answer_payload` writes for a live part: no version, so only the share
    # names the answer.
    LiveShareStore(store=presentation).create_share(
        kind="search",
        mode="live",
        title="Rollback rehearsal answer",
        write_token_sha256=None,
        cards=[],
        renderings={},
        payload={
            "identity_version": 2,
            "query": "rollback rehearsal",
            "parts": [],
            "version_parts": [
                {
                    "part_index": 0,
                    "spec_id": dataset,
                    "identity": {},
                    "entity_groups": None,
                    "variable_text": "rollback rehearsal",
                    "operations": [],
                    "assumptions": None,
                    "entry": None,
                    "content_version": None,
                    "artifact_digest": None,
                }
            ],
        },
    )
    print(json.dumps({"seeded": 11}))
    return 0


def queue_v2_job() -> int:
    """A queued v2 build job, created by the head's job store and left pending."""
    from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
    from dfo_apis.stores.database.provider import shared_pool
    from dfo_apis.stores.database.store import LiveDatasetStore
    from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate

    LiveJobStore(store=LiveDatasetStore(connections=shared_pool())).create_or_join(
        kind="build",
        dataset="spec_" + "e" * 32,
        mode="latest",
        build_rule="r1",
        estimate=Estimate(rows=1, requests=1),
        inline=False,
    )
    print(json.dumps({"queued": 1}))
    return 0


def v2_state() -> int:
    """Print the tree's state table, `migrate.V2_STATE`: per store, each code's SQL and the
    migration or protection whose absence from the other manifest triggers it."""
    from dfo_apis.stores.database.migrate import V2_STATE

    table = {
        store: {check.code: {"sql": check.sql, "trigger": check.trigger} for check in checks}
        for store, checks in V2_STATE.items()
    }
    print(json.dumps(table))
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["smoke"] and len(argv) == 3:
        return smoke(Path(argv[1]), argv[2])
    if argv[:1] == ["release"] and len(argv) == 2:
        return build_release(Path(argv[1]))
    if argv == ["seed-v2"]:
        return seed_v2()
    if argv == ["v2-state"]:
        return v2_state()
    if argv == ["queue-v2-job"]:
        return queue_v2_job()
    raise SystemExit(
        f"usage: agent.py smoke <state.json> <tree> | release <dir> | seed-v2 | queue-v2-job | v2-state, not {argv}"
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
