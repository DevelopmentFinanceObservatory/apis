"""Protected record reads use the exact named versions, without a build."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.runtime.config import PrincipalSettings
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.v2.mount import RequestLine
from dfo_apis.v2.problems import install_problem_handlers
from dfo_apis.v2.records import records_router
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell
from tests.apis.stores.database.live_database import live_database  # noqa: F401
from tests.apis.stores.database.test_saved_frames_live import _put
from tests.apis.stores.database.test_v2_versions_live import (
    _DATASET,
    _OTHER,
    _cv,
    _dataset,
    pytestmark,  # noqa: F401
    store,  # noqa: F401
)
from tests.service_accounts import accepting_test_tokens, principal_settings, service_headers

_BASE = f"/internal/datasets/records/{_DATASET}"
_DRAWN = f"{_BASE}/versions/{_cv(2)}"
_RECORDS = service_headers("records")
_VERIFY = service_headers("verify")


@pytest.fixture(autouse=True)
def _test_tokens():
    with accepting_test_tokens():
        yield


def _client(db, *, verify=None, **options):
    held = {name: Grant(name) for name in ("refresh", "verify", "records")}
    settings = PrincipalSettings(**principal_settings(held))
    principals = Principals.resolve(settings=settings)
    deps = SimpleNamespace(deadline=None, **options)
    runtime = cast(
        DatasetsRuntime,
        SimpleNamespace(
            store=db,
            settings=settings,
            verify_record=verify,
            build_services=None,
            definition_deps=lambda: deps,
            request_scope=nullcontext,
        ),
    )
    app = FastAPI()
    install_problem_handlers(app)
    cell = RuntimeCell(runtime)
    app.add_middleware(RequestLine, runtime=cell)
    app.include_router(records_router(cell, principals=lambda: principals))
    return TestClient(app)


def test_record_access_does_not_authorise_replay(store):  # noqa: F811
    with _client(store) as client:
        for method, path in (
            ("GET", f"{_BASE}/members"),
            ("GET", f"{_DRAWN}/inputs"),
            ("POST", f"{_DRAWN}/verify"),
        ):
            assert client.request(method, path).status_code == 401
            refused = client.request(method, path, headers=service_headers("refresh"))
            assert refused.status_code == 403
            assert refused.json()["code"] == "forbidden"
        denied = client.post(f"{_DRAWN}/verify", headers=_RECORDS)
        assert denied.status_code == 403
        assert denied.json()["code"] == "forbidden"
        missing = client.get(f"{_BASE}/members", headers=_RECORDS)
        assert missing.status_code == 404
        assert missing.json()["code"] == "dataset_unknown"


def test_inputs_include_the_drawn_version_and_owner_even_after_a_newer_read(store):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _dataset(tx, _OTHER)
        _put(tx, 1, dataset=_OTHER)
        _put(tx, 2, inputs={"root": _cv(1)})
        _put(tx, 3, dataset=_OTHER)

    def unexpected_verification(**_):
        raise AssertionError("an unrelated version must not reach verification")

    with _client(store, verify=unexpected_verification) as client:
        result = client.get(f"{_DRAWN}/inputs", headers=_RECORDS)
        assert result.status_code == 200, result.text
        assert result.headers["cache-control"] == "no-store"
        assert result.json() == {"inputs": [{"id": _OTHER, "content_version": _cv(1)}]}
        read = client.get(
            f"/internal/datasets/records/{_OTHER}/versions/{_cv(1)}/inputs", headers=_RECORDS
        )
        assert (read.status_code, read.json()["code"]) == (404, "not_found")
        mismatch = client.get(f"{_BASE}/versions/{_cv(1)}/inputs", headers=_RECORDS)
        assert mismatch.status_code == 404
        assert mismatch.json()["code"] == "version_unknown"
        with store.transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, replaced_by) "
                "VALUES (%s, 'test', 'replaced', %s)",
                (_cv(1), _cv(3)),
            )
        wrong = f"{_BASE}/versions/{_cv(1)}"
        for response in (
            client.get(f"{wrong}/inputs", headers=_RECORDS),
            client.post(f"{wrong}/verify", headers=_VERIFY),
        ):
            assert (response.status_code, response.json()["code"]) == (404, "version_unknown")
            assert _cv(3) not in response.text
        with store.transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
                "VALUES (%s, 'test', 'unbuilt')",
                (_cv(4),),
            )
        unbuilt = client.get(f"{_BASE}/versions/{_cv(4)}/inputs", headers=_RECORDS)
        assert (unbuilt.status_code, unbuilt.json()["code"]) == (404, "version_unknown")
        owner = wrong.replace(_DATASET, _OTHER)
        replaced = client.get(f"{owner}/inputs", headers=_RECORDS)
        assert (replaced.status_code, replaced.json()["code"]) == (410, "version_replaced")


def test_members_read_search_rows_without_promotion(store, monkeypatch, request):  # noqa: F811
    from dfo_apis.datasets.identities.adapter import build_identity_document
    from dfo_apis.datasets.identities.shape import resolve_shape
    from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
    from dfo_apis.datasets.wire.codes.materialise import SpecNotExportable
    from dfo_apis.stores.database import v2_versions as v2
    from dfo_apis.stores.specs.identity import recompute_identity
    from dfo_apis.stores.specs.registry import LiveSpecRegistry, store_v2_definition
    from dfo_apis.v2 import records
    from dfo_apis.v2.known import definition_at_id
    from dfo_data_tools.indexes.code_index.model.shared import get_index
    from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
    from tests.apis.datasets._graph_doubles import FakeMintGraphReader
    from tests.apis.v2.test_versions_live import (
        _enable_v2_identity,
        _promotable,
        _store_definition,
    )

    ref = "MalariaGrantDisbursements"
    graph = FakeMintGraphReader(
        arcs={
            ref: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("recipient",),
                "measuredProperty": ("amount",),
            }
        }
    )
    shape = resolve_shape("dcid:" + ref, graph=graph)
    document = build_identity_document(shape, scope=None)
    spec_id = recompute_identity(document).spec_id
    LiveSpecRegistry(store=store).register_definition(
        identity_definition=document, schema_version=1, supplied_spec_id=spec_id
    )
    with _client(
        store,
        graph=graph,
        enumerator=MemberEnumerator(),
        code_index=get_index(),
        settings=DatasetsBuildSettings(),
    ) as client:
        response = client.get(f"/internal/datasets/records/{spec_id}/members", headers=_RECORDS)
        assert response.status_code == 200, response.text
        assert response.json() == {"members": [{"ref": "dcid:" + ref}], "served_count": 1}

        _enable_v2_identity(monkeypatch, request)
        search_id, definition_row = _promotable()
        assert search_id != spec_id
        reader = LiveSpecReader(store=store)
        _store_definition(store, search_id, definition_row)
        assert reader.read_definition(search_id) is None
        found = client.get(f"/internal/datasets/records/{search_id}/members", headers=_RECORDS)
        assert found.status_code == 200, found.text
        assert found.json() == response.json()
        assert reader.read_definition(search_id) is None

        def no_members(*_, **kwargs):
            raise SpecNotExportable(spec_id=kwargs["spec_id"], detail="No matching member")

        with monkeypatch.context() as patch:
            patch.setattr(records, "resolve_definition_members", no_members)
            absent = client.get(f"/internal/datasets/records/{search_id}/members", headers=_RECORDS)
            assert (absent.status_code, absent.json()["code"]) == (422, "member_not_resolvable")

        # Unused-dataset cleanup retains the registry definition after the public row expires.
        with store.transaction() as tx:
            definition = definition_at_id(tx, search_id).stored
            assert definition is not None
            store_v2_definition(
                tx,
                dataset_id=search_id,
                canonical=definition.identity_bytes,
                schema_version=definition.schema_version,
            )
            tx.execute("DELETE FROM datasets.memo WHERE key_hash = %s", (search_id,))
            tx.execute("DELETE FROM datasets.v2_dataset WHERE dataset_id = %s", (search_id,))
        assert reader.read_definition(search_id) is not None
        retained = client.get(f"/internal/datasets/records/{search_id}/members", headers=_RECORDS)
        assert retained.status_code == 200, retained.text
        assert retained.json() == response.json()

        with store.transaction() as tx:
            assert v2.insert_id_mapping(
                tx, v2.IdMapping(old_id=spec_id, new_id=search_id, kind="spec_v1", support="single")
            )
        mapped = client.get(
            f"/internal/datasets/records/{spec_id}/members",
            headers=_RECORDS,
            follow_redirects=False,
        )
        assert mapped.status_code == 200, mapped.text
        assert mapped.json() == response.json()


def test_the_protected_verifier_does_not_substitute_a_different_pair(store):  # noqa: F811
    from dfo_apis.datasets.analysis.runner.requests import RootRecipeMissing

    with store.transaction() as tx:
        _dataset(tx)
        _put(tx, 1)
        _put(tx, 2, inputs={"source": _cv(1)})
    calls = []

    def compare(*, spec_id, content_version, **_):
        calls.append((spec_id, content_version))
        raise RootRecipeMissing(
            spec_id=spec_id, content_version=content_version, reason="no recipe"
        )

    with _client(store, verify=compare) as client:
        assert client.post(f"{_BASE}/versions/{_cv(3)}/verify", headers=_VERIFY).status_code == 404
        refused = client.post(f"{_DRAWN}/verify", headers=_VERIFY)
        assert calls == [(_DATASET, _cv(2))]
        assert refused.status_code == 404, refused.text
        assert refused.json()["code"] == "not_found"
