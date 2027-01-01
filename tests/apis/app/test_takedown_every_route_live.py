"""Take a version down and call every route of the contract, which must refuse it or answer without
its figures."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Any, NamedTuple

import pytest

from dfo_apis.datasets.admission.principals import Grant
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps
from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.presentation.components.mapping import mapped_component_id
from dfo_apis.presentation.components.withdraw import withdraw_drawn_on
from dfo_apis.presentation.frames.frame_store import LiveFrameStore
from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
from dfo_apis.presentation.store.revisions import LivePresentationStore
from dfo_apis.presentation.store.shares import LiveShareStore, ShareCard
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import withdrawn_datasets
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.assembler.core.write_token import write_token_digest
from dfo_data_tools.platform.wire.caller import CALLER_HEADER, CALLER_PRINCIPAL_HEADER
from tests.apis.app.test_v2_without_v1_doors import (
    _BOTH_STORES,
    _RECORDS,
    _REFRESH,
    _question_to_chart,
    _test_tokens,  # noqa: F401 (fixture)
    component_database,  # noqa: F401 (fixture)
    store,  # noqa: F401 (fixture)
)
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets.serving.builds._support import NoV1Artifacts
from tests.apis.e2e.kenya import QUESTION
from tests.apis.presentation.store.test_v2_component_map import _map
from tests.apis.stores.database.live_database import (
    live_database,  # noqa: F401 (fixture)
    live_params,
)
from tests.apis.v2.support import contract
from tests.fixtures import PinnedDatetime
from tests.service_accounts import service_headers
from tests.stored_components import create_component

_VERIFY = "verify-secret"
_WRITE_TOKEN = "shw_" + "a" * 22
_NEW_TOKEN = "shw_" + "b" * 22


class _Call(NamedTuple):
    """A request for the version taken down, and the status it gets then. `reads` says that the
    same request answered before the takedown."""

    status: int
    reads: bool = True
    query: Mapping[str, str] = MappingProxyType({})
    body: Any = None
    headers: Mapping[str, str] = MappingProxyType({})


_PLACED = {"dataset": "{dataset}", "version": "{version}"}
_CHART = {"kind": "line", "source": _PLACED, "select": {"intent": {}}}
_FILTER = {
    "derive": {
        "inputs": {"a": _PLACED},
        "steps": [{"id": "s", "op": "filter", "input": "a", "where": {"period": "latest"}}],
    }
}
_EDIT = {
    "part": 0,
    "variableText": "population",
    "entry": {
        "entry_kind": "parsed",
        "part": {"variable_text": "population", "entities": [{"text": "Kenya"}]},
    },
}
_CALLS = {
    "POST /v2/search/resolve": _Call(200, body={"question": QUESTION}),
    "POST /v2/datasets": _Call(410, reads=False, body=_FILTER),
    "GET /v2/datasets/{id}": _Call(200),
    "GET /v2/datasets/{id}/options": _Call(200, query={"axis": "unit"}),
    "POST /v2/datasets/{id}/versions": _Call(410, body={}),
    "GET /v2/datasets/{id}/versions": _Call(200),
    "GET /v2/datasets/{id}/versions/{cv}": _Call(410),
    "GET /v2/datasets/{id}/versions/{cv}/data": _Call(410),
    "GET /v2/jobs/{id}": _Call(200),
    "POST /v2/components": _Call(
        410, reads=False, body=_CHART, headers={"Idempotency-Key": "b" * 32}
    ),
    "GET /v2/components": _Call(200, query={"owner": "me"}),
    "GET /v2/components/{id}": _Call(410),
    "PATCH /v2/components/{id}": _Call(
        410,
        reads=False,
        body={"title": "Other"},
        headers={"Content-Type": "application/merge-patch+json"},
    ),
    "POST /v2/components/{id}/fix": _Call(410, reads=False, body={}),
    "GET /v/{cv}": _Call(410),
    "GET /v/{cv}/data": _Call(410),
    "POST /internal/search/restore": _Call(200, body={"query": QUESTION, "edits": [_EDIT]}),
    "GET /internal/presentation/components/{id}/drawing": _Call(410),
    "GET /internal/presentation/components/{id}/legacy": _Call(410),
    "GET /internal/presentation/components/{id}/legacy/data": _Call(410, query={"revision": "1"}),
    "POST /internal/presentation/shares": _Call(
        410,
        reads=False,
        body={
            "latest": False,
            "cards": [{"component_id": "{card}", "revision": 1}],
            "write_token": _NEW_TOKEN,
        },
    ),
    "GET /internal/presentation/shares/{id}": _Call(200),
    "GET /internal/presentation/shares/{id}/history": _Call(200),
    "GET /internal/presentation/shares/{id}/slots/{slot}": _Call(410),
    "GET /internal/presentation/shares/{id}/slots/{slot}/data": _Call(410),
    "POST /internal/presentation/shares/{id}/snapshot": _Call(410, reads=False),
    "GET /internal/presentation/datasets/{id}/versions/{cv}/reference": _Call(410),
    "GET /internal/presentation/datasets/{id}/versions/{cv}/drawing": _Call(410),
    # The version has no v1 recipe, stored file of a digest, or calculation to read. Its export is
    # in `test_stored_files_live.py`.
    "GET /internal/presentation/exports/{id}": _Call(404, reads=False),
    "GET /internal/presentation/datasets/{id}/versions/{cv}/recipe": _Call(404, reads=False),
    "GET /internal/presentation/datasets/{id}/versions/{cv}/files/{digest}": _Call(
        410, reads=False
    ),
    "GET /internal/presentation/datasets/{id}/versions/{cv}/download": _Call(410, reads=False),
    "GET /internal/datasets/records/{id}/versions/{cv}/inputs": _Call(410, reads=False),
    "POST /internal/datasets/records/{id}/versions/{cv}/verify": _Call(410, reads=False),
    "GET /internal/datasets/records/{id}/members": _Call(200),
    # Last, since each ends what the calls above read.
    "DELETE /v2/components/{id}": _Call(410, reads=False),
    "DELETE /internal/presentation/shares/{id}": _Call(204, reads=False),
}
_READ_NO_VERSION = {
    "GET /v2",
    "GET /v2/openapi.json",
    "GET /v2/graph/node",
    "GET /v2/graph/node/detail",
    "GET /v2/graph/node/members",
    "GET /internal/search/catalogue",
    "POST /internal/search/stated-scope",
    "POST /internal/datasets/imports",
    "GET /internal/presentation/catalogue",
    "GET /internal/graph/schema",
    "GET /internal/graph/schema/terms",
    "GET /internal/graph/schema/terms/un_system",
    "GET /internal/graph/schema/usage",
    "GET /internal/graph/schema/usage/base",
    "GET /internal/graph/schema/usage/un_system",
    "GET /internal/graph/schema/node",
    "POST /internal/graph/schema/check",
    "GET /internal/graph/schema/search",
    "GET /internal/graph/nodes",
    "GET /internal/graph/names",
    "GET /internal/graph/codes",
}
"""The routes that serve the graph, the code lists, the contract or a definition alone."""

_FIGURES = {"value", "preview", "points", "rows", "series", "files", "sha256"}
"""The members that hold a version's figures, or its files."""


def test_every_route_says_what_it_does_after_a_takedown():
    routes = {
        f"{method.upper()} {path}"
        for path, operations in contract()["paths"].items()
        for method in operations
        if method in ("get", "post", "patch", "put", "delete")
    }
    assert routes == _CALLS.keys() | _READ_NO_VERSION
    assert not _CALLS.keys() & _READ_NO_VERSION


def _figures(answer: object, at: str = "") -> Iterator[str]:
    """Where in `answer` a member of `_FIGURES` holds something."""
    if isinstance(answer, dict):
        for name, held in answer.items():
            if name in _FIGURES and held not in (None, [], {}):
                yield f"{at}/{name}"
            else:
                yield from _figures(held, f"{at}/{name}")
    elif isinstance(answer, list):
        for index, held in enumerate(answer):
            yield from _figures(held, f"{at}/{index}")


def _filled(value: Any, names: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {key: _filled(held, names) for key, held in value.items()}
    if isinstance(value, list):
        return [_filled(held, names) for held in value]
    return value.format_map(names) if isinstance(value, str) else value


@pytest.mark.live
@_BOTH_STORES
@pytest.mark.usefixtures("live_database", "_test_tokens")
def test_no_route_serves_a_version_that_was_taken_down(
    tmp_path, serve_catalogue, monkeypatch, request
):
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    # The recorded readings state the pinned year.
    monkeypatch.setattr("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime)
    for name, value in live_params().items():
        monkeypatch.setenv(name.replace("MIGRATOR", "RUNTIME"), value)
    # Search reads the withdrawn datasets again for each answer.
    monkeypatch.setattr(withdrawn_datasets, "KEPT_S", 0)
    presentation: dict[str, Any] = {}

    def share_stores(rig, components):
        # Withdrawn versions are refused before the check runs.
        rig.runtime = replace(rig.runtime, verify_record=pytest.fail)
        built = rig.runtime.build_services
        no_v1 = NoV1Artifacts()
        presentation.update(
            revision_store=LivePresentationStore(
                store=components, check=refusing_withdrawn(rig.store)
            ),
            share_store=LiveShareStore(store=components),
            frame_store=LiveFrameStore(
                snapshots=FakeSnapshotReader(),
                artifacts=no_v1,  # ty: ignore[invalid-argument-type]
                graph=None,
                reference_writer=no_v1,  # ty: ignore[invalid-argument-type]
                allowances=None,
                keeping=KeepingDeps(store=rig.store, copies=built.copies, objects=built.reads),
            ),
        )
        return presentation

    with _question_to_chart(
        tmp_path, serve_catalogue, monkeypatch, request, share_stores, {_VERIFY: Grant.verify}
    ) as made:
        frame = FrameRef(spec_id=made.dataset, content_version=made.version)
        card = create_component(
            intent={
                "type": "line_chart",
                "frame_ref": {"spec_id": made.dataset, "content_version": made.version},
                "select": {"stat_var": "dcid:Count_Person", "observationAbout": "country/KEN"},
                "title": "Population",
            },
            frame_store=presentation["frame_store"],
            revision_store=presentation["revision_store"],
            release_registry=BakedReleaseRegistry(),
        ).component_id
        share = presentation["share_store"].create_share(
            kind="card",
            mode="live",
            title=None,
            write_token_sha256=write_token_digest(_WRITE_TOKEN),
            cards=[ShareCard(card, 1, frame)],
            renderings={},
        )
        copies = made.rig.runtime.build_services.copies
        assert _map(made.components, made.rig.store, copies).deferred == 0
        page = mapped_component_id(made.components, card)
        names = {"dataset": made.dataset, "version": made.version, "card": card}

        def ask(route: str, call: _Call):
            method, path = route.split(" ")
            held = {
                "/datasets/": made.dataset,
                "/jobs/": made.job,
                "/legacy/data": card,
                "/legacy": page,
                "/components/": made.chart,
                "/shares/": share.id,
            }
            url = path.format(
                id=next((id_ for part, id_ in held.items() if part in path), None),
                cv=made.version,
                slot="1",
                digest="sha256:" + "0" * 64,
            )
            if path.startswith("/internal/"):
                secret = _REFRESH
                if "/records/" in path:
                    secret = _VERIFY if path.endswith("/verify") else _RECORDS
                headers = {
                    **service_headers(secret),
                    "x-dfo-write-token": _WRITE_TOKEN,
                    CALLER_PRINCIPAL_HEADER: "caller-secret",
                    CALLER_HEADER: "user:" + "0" * 32,
                }
            else:
                headers = dict(made.owner)
            if method in ("PATCH", "DELETE") or path.endswith("/fix"):
                headers["If-Match"] = etag
            return made.client.request(
                method,
                url,
                params=call.query,
                json=_filled(call.body, names),
                headers={**headers, **call.headers},
            )

        etag = made.client.get(f"/v2/components/{made.chart}", headers=made.owner).headers["etag"]
        before = {route: ask(route, call) for route, call in _CALLS.items() if call.reads}
        assert {route: answer.text for route, answer in before.items() if answer.is_error} == {}

        taken = take_down(
            made.rig.store,
            {Tier.working: made.rig.files.objects, Tier.pinned: made.rig.files.pinned},
            version_id=made.version,
            reason="wrong figures",
            withdrawn_by="ops",
        )
        withdraw_drawn_on(
            presentation=made.components,
            datasets=made.rig.store,
            versions=taken.withdrawn,
            cause=f"takedown:{made.version}",
            by="ops",
        )

        after = {route: ask(route, call) for route, call in _CALLS.items()}
    statuses = {route: answer.status_code for route, answer in after.items()}
    assert statuses == {route: call.status for route, call in _CALLS.items()}
    shown = {
        route: found
        for route, answer in after.items()
        if answer.is_success and answer.content and (found := list(_figures(answer.json())))
    }
    assert shown == {}
