"""Exercise shared share operations with the real Presentation lifespan and local stores."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import timedelta
from functools import partial

import httpx
from anyio.from_thread import BlockingPortal, start_blocking_portal
from fastapi import FastAPI, Request, Response
from pydantic import SecretStr

from dfo_apis.presentation.shares import operations
from dfo_apis.presentation.shares.models import CreateShareBody, ShareCardsBody
from dfo_apis.presentation.store.shares import LiveShareStore
from dfo_data_tools.assembler.pipeline.write import write_component
from dfo_data_tools.assembler.testing.fakes import FakeReleaseRegistry, FakeRevisionStore
from dfo_data_tools.platform.runtime.config import CallerSettings
from tests.apis.presentation.shares.support import (
    _MOVED_BY,
    MOVED,
    STORED,
    Allowances,
    _Clock,
    _frame,
    _Newest,
    _RefusingFrameStore,
)
from tests.apis.presentation.store.conftest import FakePresentationStore, none_withdrawn


class ShareOperations:
    def __init__(self, *, deps: operations.SharesDeps, portal: BlockingPortal) -> None:
        self.deps = deps
        self._portal = portal

    @property
    def frame_store(self) -> _RefusingFrameStore:
        assert isinstance(self.deps.frame_store, _RefusingFrameStore)
        return self.deps.frame_store

    @property
    def newest(self) -> _Newest:
        assert isinstance(self.deps.newest, _Newest)
        return self.deps.newest

    @property
    def clock(self) -> _Clock:
        assert isinstance(self.deps.now, _Clock)
        return self.deps.now

    def later(self, **delta: float) -> None:
        self.clock.at += timedelta(**delta)

    def card(self, intent: Mapping[str, object] | None = None) -> str:
        reply = write_component(
            intent=intent
            or {
                "type": "line_chart",
                "frame_ref": {"spec_id": STORED.spec_id, "content_version": STORED.content_version},
                "select": {
                    "stat_var": "dcid:MalariaGrantDisbursements",
                    "recipient": "country/ETH",
                },
                "title": "Malaria grants to Ethiopia",
            },
            frame_store=self.frame_store,
            revision_store=self.deps.revision_store,
            release_registry=self.deps.release_registry,
        )
        return reply.component_id

    def create(self, **fields) -> httpx.Response:
        body = CreateShareBody.model_validate(fields)
        sent = self._portal.call(operations.create_share, body, _visitor_request(), self.deps)
        return _reply(sent)

    def share(self, *component_ids: str, latest: bool, kind: str = "card") -> dict:
        sent = self.create(
            cards=[{"component_id": cid, "revision": 1} for cid in component_ids],
            latest=latest,
            kind=kind,
        )
        assert sent.status_code == 201
        return sent.json()

    def replace(self, share_id: str, *component_ids: str, token: str) -> httpx.Response:
        body = ShareCardsBody.model_validate(
            {"cards": [{"component_id": cid, "revision": 1} for cid in component_ids]}
        )
        return _reply(
            self._portal.call(
                operations.replace_share, share_id, body, _visitor_request(), self.deps, token
            )
        )

    def delete(self, share_id: str, *, token: str) -> httpx.Response:
        return _reply(self._portal.call(operations.delete_share, share_id, self.deps, token))

    def snapshot(self, share_id: str, *, token: str) -> httpx.Response:
        return _reply(
            self._portal.call(
                operations.post_share_snapshot, share_id, _visitor_request(), self.deps, token
            )
        )

    def read(self, share_id: str) -> httpx.Response:
        return _reply(self._portal.call(operations.read_share, share_id, self.deps))

    def history(self, share_id: str) -> httpx.Response:
        return _reply(self._portal.call(operations.read_share_history, share_id, self.deps))

    def data(self, share_id: str, slot: int = 1, **pair: str) -> httpx.Response:
        return _reply(
            self._portal.call(
                partial(operations.read_share_slot_data, share_id, self.deps, slot, **pair)
            )
        )

    def slot_card(self, share_id: str, slot: int = 1, **pair: str) -> httpx.Response:
        return _reply(
            self._portal.call(
                partial(operations.read_share_slot_card, share_id, self.deps, slot, **pair)
            )
        )


def _visitor_request() -> Request:
    return Request({"type": "http", "headers": [(b"x-forwarded-for", b"203.0.113.7")]})


def _reply(response: Response) -> httpx.Response:
    return httpx.Response(response.status_code, headers=response.raw_headers, content=response.body)


@contextmanager
def serving_shares(
    release_registry: FakeReleaseRegistry | None = None,
    *,
    share_store: LiveShareStore | None = None,
) -> Iterator[ShareOperations]:
    frames = _RefusingFrameStore()
    frames.put(resolved_frame=_frame(STORED))
    frames.put(resolved_frame=_frame(MOVED, moved_by=_MOVED_BY))
    lifespan = operations.build_shares_lifespan(
        release_registry=release_registry,
        frame_store=frames,
        revision_store=FakeRevisionStore(),
        share_store=share_store
        if share_store is not None
        else LiveShareStore(store=FakePresentationStore()),
        check_frame=none_withdrawn,
        allowances=Allowances(limit=50),
        caller=CallerSettings(caller_hmac_key=SecretStr("share-data-test-key")),
        newest=_Newest(),
        now=_Clock(),
    )
    with open_share_operations(lifespan) as shares:
        yield shares


@contextmanager
def open_share_operations(lifespan) -> Iterator[ShareOperations]:
    app = FastAPI()
    with (
        start_blocking_portal(backend="asyncio") as portal,
        portal.wrap_async_context_manager(lifespan(app)),
    ):
        yield ShareOperations(
            deps=getattr(app.state, operations.SHARES_DEPS_SLOT.name), portal=portal
        )
