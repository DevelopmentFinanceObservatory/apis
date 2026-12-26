"""The shares door: every publication rule vector over HTTP, the share allowance and its refund,
the live share's data-card limit, pinning on create and replace, ids kept from the website, the
share import and its principal, take-down, and a burst of reads over its executor. Also the card allowance the components door
spends on create and revise."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from dfo_client_contract import rule
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import SecretStr

from dfo_apis.datasets.admission.allowance import (
    AllowanceExhausted,
    AllowanceKind,
    LiveAllowanceLedger,
)
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.admission.retention_admission import (
    OpenPinBudgetExhausted,
    PinBudgetExhausted,
    PinUnitHeld,
    copy_to_pinned,
)
from dfo_apis.maintenance import references
from dfo_apis.presentation.app import presentation_surface
from dfo_apis.presentation.config import PRESENTATION_COMPONENTS_MAX_CONCURRENCY
from dfo_apis.presentation.reads.live import LiveFrames
from dfo_apis.presentation.shares import operations as shares_operations
from dfo_apis.presentation.shares.door import (
    MAX_SHARE_PAYLOAD_BYTES,
    build_shares_door,
    classify_shares_exception,
)
from dfo_apis.presentation.store import shares as shares_store
from dfo_apis.presentation.store.ids import mint_share_id
from dfo_apis.presentation.store.shares import LiveShareStore, ShareCard, ShareRecord
from dfo_apis.presentation.store.store_errors import PresentationStoreUnavailable
from dfo_apis.stores.artifacts.store import Tier
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from dfo_data_tools.assembler.core.write_token import (
    SHARE_WRITE_TOKEN_PREFIX,
    mint_write_token,
    request_digest,
    write_token_digest,
)
from dfo_data_tools.assembler.testing.fakes import (
    FakeFrameStore,
    FakeReleaseRegistry,
    FakeRevisionStore,
)
from dfo_data_tools.assembler.testing.frames import malaria_ethiopia_resolved_frame
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.web.app import create_app
from dfo_data_tools.platform.wire.caller import Caller, address_key
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint, registered_status
from dfo_data_tools.platform.wire.problem import ProblemDetails, Refusal
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.presentation.store.conftest import FakePresentationStore, none_withdrawn

_SITE = "https://site.example"
_HMAC_KEY = "share-door-test-key"
_ADDRESS = "203.0.113.7"
_HEADERS = {"x-forwarded-for": _ADDRESS}
_TOKEN_HEADER = "x-dfo-write-token"
_CARD_NAMES = ("cmp_a", "cmp_b", "cmp_c", "cmp_d", "cmp_e")
_PRINCIPAL_HEADER = "x-dfo-principal"
_IMPORT_PRINCIPAL = "site-share-import"
_VERIFY_PRINCIPAL = "probe-verify"
_REFRESH_PRINCIPAL = "site-refresh"
_PRINCIPALS = Principals(
    header=_PRINCIPAL_HEADER,
    secrets=(
        ("ai-publish", Grant.publish),
        (_IMPORT_PRINCIPAL, Grant.share_import),
        (_REFRESH_PRINCIPAL, Grant.refresh),
        (_VERIFY_PRINCIPAL, Grant.verify),
    ),
)


class Allowances:
    """An `AllowanceLedger` that admits `limit` spends of each kind per caller and records each
    unit held. `spent` lists the share units, `cards` the card units."""

    def __init__(self, *, limit: int) -> None:
        self.limit = limit
        self.held: list[tuple[str, AllowanceKind]] = []

    @property
    def spent(self) -> list[tuple[str, AllowanceKind]]:
        return [unit for unit in self.held if unit[1] == AllowanceKind.share]

    @property
    def cards(self) -> list[tuple[str, AllowanceKind]]:
        return [unit for unit in self.held if unit[1] == AllowanceKind.card]

    def spend(self, caller: Caller, kind: AllowanceKind, now: datetime) -> None:
        if self.held.count((caller.key, kind)) >= self.limit:
            raise AllowanceExhausted(kind=kind, limit=self.limit, now=now)
        self.held.append((caller.key, kind))

    def refund(self, caller: Caller, kind: AllowanceKind, now: datetime) -> None:
        self.held.remove((caller.key, kind))


class _Door:
    """A composed app with the shares door over fakes, and five cards made through it."""

    def __init__(self, client: TestClient, *, share_store, allowances, frame_store) -> None:
        self.client = client
        self.share_store = share_store
        self.allowances = allowances
        self.frame_store = frame_store
        self.cards = {name: self._create_card(name) for name in _CARD_NAMES}

    def _create_card(self, name: str) -> str:
        intent = {
            "type": "line_chart",
            "frame_ref": {
                "spec_id": "spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
                "content_version": "cv_f4a81c22d9075e3ba61c2ee98f83b405",
            },
            "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
            "window": {"start": "2015", "end": "2024"},
            "title": f"Card {name}",
        }
        resp = self.client.post(
            "/api/presentation/components", json={"intent": intent}, headers=_HEADERS
        )
        assert resp.status_code == 201, resp.json()
        return resp.json()["component_id"]

    def share(self, names, *, latest: bool, title: str | None = None, kind: str | None = None):
        body: dict[str, object] = {
            "cards": [{"component_id": self.cards[name], "revision": 1} for name in names],
            "latest": latest,
        }
        if title is not None:
            body["title"] = title
        if kind is not None:
            body["kind"] = kind
        return self.client.post("/api/presentation/shares", json=body, headers=_HEADERS)

    def replace(self, share_id: str, names, *, token: str | None):
        return self.client.put(
            f"/api/presentation/shares/{share_id}",
            json={"cards": [{"component_id": self.cards[name], "revision": 1} for name in names]},
            headers=_HEADERS | ({_TOKEN_HEADER: token} if token is not None else {}),
        )

    def unshare(self, share_id: str, *, token: str | None):
        return self.client.delete(
            f"/api/presentation/shares/{share_id}",
            headers={_TOKEN_HEADER: token} if token is not None else {},
        )

    def read(self, share_id: str):
        return self.client.get(f"/api/presentation/shares/{share_id}")

    def import_share(
        self, share_id: str, body: dict[str, object], *, principal: str | None = _IMPORT_PRINCIPAL
    ):
        return self.client.put(
            f"/api/presentation/shares/{share_id}/import",
            json=body,
            headers={_PRINCIPAL_HEADER: principal} if principal is not None else {},
        )

    def shown(self, share_id: str) -> dict[str, object]:
        """The share as a publication vector states it, read back over HTTP."""
        resp = self.read(share_id)
        assert resp.status_code == 200, resp.json()
        body = resp.json()
        names = {component_id: name for name, component_id in self.cards.items()}
        return {
            "kind": body["kind"],
            "latest": body["mode"] == "live",
            "slots": [
                {
                    "slot": slot["slot"],
                    "card": names[slot["card"]["component_id"]] if slot["card"] else None,
                }
                for slot in body["slots"]
            ],
        }


class _NothingWithdrawn:
    """A dataset store with no row, so no version it is asked about is withdrawn."""

    @contextmanager
    def transaction(self, *, deadline: float | None = None):
        yield SimpleNamespace(fetch_all=lambda *_: [], fetch_one=lambda *_: None)


def _client(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    *,
    share_store: LiveShareStore,
    allowances: Allowances,
    principals: Principals | None,
    caller_settings: CallerSettings,
) -> TestClient:
    surface = presentation_surface(
        frame_store=frame_store,
        revision_store=FakeRevisionStore(),
        release_registry=release_registry,
        share_store=share_store,
        check_frame=none_withdrawn,
        allowances=allowances,
        caller_settings=caller_settings,
        principals=principals,
        dataset_store=_NothingWithdrawn(),
    )
    return TestClient(create_app([surface]), raise_server_exceptions=False)


@contextmanager
def _serving(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    *,
    principals: Principals | None,
) -> Iterator[_Door]:
    share_store = LiveShareStore(store=FakePresentationStore())
    allowances = Allowances(limit=50)
    with _client(
        release_registry,
        frame_store,
        share_store=share_store,
        allowances=allowances,
        principals=principals,
        caller_settings=CallerSettings(caller_hmac_key=SecretStr(_HMAC_KEY)),
    ) as client:
        yield _Door(client, share_store=share_store, allowances=allowances, frame_store=frame_store)


@pytest.fixture
def door(release_registry: FakeReleaseRegistry, frame_store: FakeFrameStore) -> Iterator[_Door]:
    with _serving(release_registry, frame_store, principals=_PRINCIPALS) as served:
        yield served


def _assert_refused(resp, *, status: int, code: str) -> dict:
    assert resp.status_code == status, resp.json()
    body = resp.json()
    assert body["code"] == code
    ProblemDetails.model_validate(body)
    return body


_PUBLICATION = rule("publication")
# The status each refusal code a publication vector names answers; any other code is a
# write-token refusal, 403.
_VECTOR_ERROR_STATUS = {"request_invalid": 400, "not_found": 404, "share_not_replaceable": 409}


def _shown_as(door: _Door, share_id: str, expected: dict) -> dict[str, object]:
    """The share read back, with `kind` only when the vector's outcome states one."""
    shown = door.shown(share_id)
    if "kind" not in expected:
        shown.pop("kind")
    return shown


@pytest.mark.parametrize(
    "vector", _PUBLICATION["vectors"], ids=[v["name"] for v in _PUBLICATION["vectors"]]
)
def test_publication_vector(door: _Door, vector: dict):
    # A share made with several cards is a canvas share, whatever kind a tokenless import names,
    # and one made with one card takes the step's kind, a card share when it names none. An
    # outcome without `kind`, from a spec-kit before outcomes named it, is compared without it.
    named = {card for step in vector["steps"] for card in step.get("cards", ())}
    for card in sorted(named - door.cards.keys()):
        door.cards[card] = door._create_card(card)
    # A step on a share no step created, or whose create was refused, names an id never minted.
    unknown = (mint_share_id(), None)
    shares: dict[str, tuple[str, str | None]] = {}
    for step, outcome in zip(vector["steps"], vector["outcomes"], strict=True):
        name = step["share"]
        if step["op"] == "share":
            kind = "canvas" if len(step["cards"]) > 1 else (step.get("kind") or "card")
        if step["op"] == "share" and step.get("tokenless"):
            # A guest's share, as the website import stores it: no write token at all.
            share_id = mint_share_id()
            imported = door.import_share(
                share_id,
                _import_body(
                    door,
                    token=None,
                    kind=step.get("kind", "card"),
                    mode="live" if step["latest"] else "snapshot",
                    slots=[
                        {"component_id": door.cards[card], "revision": 1, "frame": None}
                        for card in step["cards"]
                    ],
                ),
            )
            assert imported.status_code == 201, imported.json()
            shares[name] = (share_id, None)
            assert _shown_as(door, share_id, outcome["share"]) == outcome["share"]
            assert door.read(share_id).json()["kind"] == kind
            continue
        if step["op"] == "share":
            resp = door.share(step["cards"], latest=step["latest"], kind=step.get("kind"))
            if "error" not in outcome:
                assert resp.status_code == 201, resp.json()
                assert resp.json()["latest"] is step["latest"]
                shares[name] = (resp.json()["id"], resp.json()["write_token"])
                assert _shown_as(door, shares[name][0], outcome["share"]) == outcome["share"]
                assert door.read(shares[name][0]).json()["kind"] == kind
                continue
        else:
            share_id, held = shares.get(name, unknown)
            presented = {
                None: None,
                "held": held or mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX),
                "other": mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX),
            }[step.get("write_token")]
            if step["op"] == "replace":
                resp = door.replace(share_id, step["cards"], token=presented)
            elif step["op"] == "unshare":
                resp = door.unshare(share_id, token=presented)
            else:
                assert step["op"] == "read"
                resp = door.read(share_id)

        if "error" in outcome:
            status = _VECTOR_ERROR_STATUS.get(outcome["error"], 403)
            body = _assert_refused(resp, status=status, code=outcome["error"])
            assert body["retryable"] is False
        elif "removed" in outcome:
            assert resp.status_code == 204
            assert door.read(share_id).status_code == 404
        else:
            assert resp.status_code == 200, resp.json()
            assert _shown_as(door, share_id, outcome["share"]) == outcome["share"]


def test_a_create_returns_the_page_embed_and_slot_data_urls_and_a_write_token(door: _Door):
    resp = door.share(["cmp_a", "cmp_b"], latest=True, title="German ODA", kind="canvas")

    assert resp.status_code == 201
    body = resp.json()
    share_id = body["id"]
    assert body == {
        "id": share_id,
        "url": f"{_SITE}/s/{share_id}",
        "embed_url": f"{_SITE}/embed/{share_id}",
        "data_urls": [
            f"{_SITE}/api/v1/presentation/shares/{share_id}/slots/1/data",
            f"{_SITE}/api/v1/presentation/shares/{share_id}/slots/2/data",
        ],
        "write_token": body["write_token"],
        "revision": 1,
        "latest": True,
    }
    assert body["write_token"].startswith("shw_")
    assert len(share_id) == 8 and share_id.isalnum()


def _create_with_token(door: _Door, token: str, *, names=("cmp_a",), title: str | None = None):
    body: dict[str, object] = {
        "cards": [{"component_id": door.cards[name], "revision": 1} for name in names],
        "latest": True,
        "write_token": token,
    }
    if title is not None:
        body["title"] = title
    return door.client.post("/api/presentation/shares", json=body, headers=_HEADERS)


def test_a_retried_create_with_the_clients_token_answers_the_first_share(door: _Door):
    token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
    first = _create_with_token(door, token)

    retried = _create_with_token(door, token)

    assert (first.status_code, retried.status_code) == (201, 201)
    assert retried.json() == first.json()
    assert first.json()["write_token"] == token
    assert len(door.allowances.spent) == 1
    # The token is the share's: it changes the share the create made.
    replaced = door.replace(first.json()["id"], ["cmp_b"], token=token)
    assert replaced.status_code == 200, replaced.json()


def _sdk_python_create(cards: list[dict[str, object]], token: str) -> dict[str, object]:
    # dfo/_datasets/shares.py `share`: json={"cards": shown, "latest": latest, "write_token": token}
    return {"cards": cards, "latest": True, "write_token": token}


def _sdk_typescript_create(cards: list[dict[str, object]], token: str) -> dict[str, object]:
    # datasets/shares.ts `share`: json: { cards: shown, latest, write_token: token }
    return {"cards": cards, "latest": True, "write_token": token}


@pytest.mark.parametrize(
    ("names", "kind"),
    [(["cmp_a", "cmp_b", "cmp_c"], "canvas"), (["cmp_a"], "card")],
    ids=["several", "one"],
)
@pytest.mark.parametrize(
    "create_body", [_sdk_python_create, _sdk_typescript_create], ids=["python", "typescript"]
)
def test_an_sdk_share_of_several_cards_is_a_canvas_its_replace_resizes(
    door: _Door, create_body, names: list[str], kind: str
):
    """The SDKs name no kind, so a share of several cards is a canvas and a share of one a card.
    A replace with another count, sent with the token in its header as the SDKs send it,
    succeeds. Several cards make a card share a canvas, and one card leaves a canvas one."""
    token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
    cards = [{"component_id": door.cards[name], "revision": 1} for name in names]

    created = door.client.post(
        "/api/presentation/shares", json=create_body(cards, token), headers=_HEADERS
    )

    assert created.status_code == 201, created.json()
    share_id = created.json()["id"]
    assert door.read(share_id).json()["kind"] == kind
    assert door.shown(share_id)["slots"] == [
        {"slot": n, "card": name} for n, name in enumerate(names, start=1)
    ]
    for replacement in (["cmp_e", "cmp_a", "cmp_b", "cmp_c"], ["cmp_d"]):
        replaced = door.client.put(
            f"/api/presentation/shares/{share_id}",
            json={
                "cards": [{"component_id": door.cards[name], "revision": 1} for name in replacement]
            },
            headers=_HEADERS | {_TOKEN_HEADER: token},
        )
        assert replaced.status_code == 200, replaced.json()
        assert door.read(share_id).json()["kind"] == "canvas"
        assert [slot["card"] for slot in door.shown(share_id)["slots"]][: len(replacement)] == (
            replacement
        )


@pytest.mark.parametrize("kind", [None, "card"], ids=["no-kind", "card-kind"])
def test_a_retry_of_a_card_share_stored_with_several_cards_answers_it(
    door: _Door, kind: str | None
):
    """A card share stored with two cards, whose create reply was lost: its exact retry answers
    that share, ahead of the card count the kind takes."""
    token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
    cards = [{"component_id": door.cards[name], "revision": 1} for name in ("cmp_a", "cmp_b")]
    stored = door.share_store.create_share(
        kind="card",
        mode="live",
        title=None,
        write_token_sha256=write_token_digest(token),
        cards=[
            ShareCard(component_id=card["component_id"], revision=1, frame=None) for card in cards
        ],
        renderings={},
        create_request_sha256=request_digest(
            {"cards": cards, "latest": True, "title": None, "kind": "card", "payload": None},
            pointer="/payload",
        ),
    )
    body: dict[str, object] = {"cards": cards, "latest": True, "write_token": token}
    if kind is not None:
        body["kind"] = kind

    resp = door.client.post("/api/presentation/shares", json=body, headers=_HEADERS)

    assert resp.status_code == 201, resp.json()
    assert resp.json()["id"] == stored.id
    assert door.allowances.spent == []


def test_a_create_whose_pin_fails_gives_its_unit_back_so_the_retry_spends_one(
    door: _Door, monkeypatch: pytest.MonkeyPatch
):
    token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
    pin = door.frame_store.pin

    def unavailable(**_: object) -> bool:
        raise FrameUnavailable(reason="io", detail="the pin failed")

    monkeypatch.setattr(door.frame_store, "pin", unavailable)
    failed = _create_with_token(door, token)
    monkeypatch.setattr(door.frame_store, "pin", pin)
    retried = _create_with_token(door, token)

    assert (failed.status_code, retried.status_code) == (503, 201)
    assert len(door.allowances.spent) == 1


@pytest.mark.parametrize(
    ("change", "status", "code"),
    [
        ({"title": "Another"}, 400, "request_invalid"),
        ({"names": ("cmp_b",)}, 400, "request_invalid"),
        ({"unshared": True}, 404, "not_found"),
    ],
    ids=["other-title", "other-cards", "share-taken-down"],
)
def test_a_create_reusing_a_token_for_another_body_or_a_deleted_share_is_refused(
    door: _Door, change: dict, status: int, code: str
):
    token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
    first = _create_with_token(door, token).json()
    if change.pop("unshared", False):
        assert door.unshare(first["id"], token=token).status_code == 204

    resp = _create_with_token(door, token, **change)

    body = _assert_refused(resp, status=status, code=code)
    assert body["retryable"] is False
    if code == "request_invalid":
        assert body["pointer"] == "/write_token"
    assert len(door.allowances.spent) == 1


@pytest.mark.parametrize(
    "token",
    [
        mint_write_token(prefix="cmw_"),
        SHARE_WRITE_TOKEN_PREFIX + "short",
        mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX) + "x",
    ],
    ids=["component-prefix", "too-short", "too-long"],
)
def test_a_create_with_a_malformed_token_refuses_request_invalid_and_spends_nothing(
    door: _Door, token: str
):
    body = _assert_refused(_create_with_token(door, token), status=400, code="request_invalid")
    assert body["pointer"] == "/write_token"
    assert door.allowances.spent == []


def test_a_replace_keeps_every_slot_url(door: _Door):
    created = door.share(["cmp_a", "cmp_b"], latest=True, kind="canvas").json()

    replaced = door.replace(created["id"], ["cmp_c"], token=created["write_token"]).json()

    assert replaced["data_urls"] == created["data_urls"]
    assert (replaced["url"], replaced["embed_url"]) == (created["url"], created["embed_url"])
    assert replaced["revision"] == 2
    assert "write_token" not in replaced


def _create_of_kind(door: _Door, kind: str, names: list[str], *, latest: bool) -> dict:
    resp = door.client.post(
        "/api/presentation/shares",
        json={
            "cards": [{"component_id": door.cards[name], "revision": 1} for name in names],
            "latest": latest,
            "kind": kind,
            "payload": [],
        },
        headers=_HEADERS,
    )
    assert resp.status_code == 201, resp.json()
    return resp.json()


def test_a_replace_gives_a_live_cardless_kind_no_cards(door: _Door):
    created = _create_of_kind(door, "search", [], latest=True)

    resp = door.replace(created["id"], ["cmp_a"], token=created["write_token"])

    _assert_refused(resp, status=400, code="request_invalid")
    assert door.read(created["id"]).json()["slots"] == []


def test_a_replace_of_a_conversation_share_is_refused_as_a_snapshot(door: _Door):
    created = _create_of_kind(door, "conversation", [], latest=False)

    resp = door.replace(created["id"], ["cmp_a"], token=created["write_token"])

    _assert_refused(resp, status=409, code="share_not_replaceable")
    assert door.read(created["id"]).json()["slots"] == []


@pytest.mark.parametrize(
    ("kind", "names", "replacement"),
    [
        ("canvas", ["cmp_a"], []),
        ("canvas", [], ["cmp_a", "cmp_b"]),
        ("card", ["cmp_a"], ["cmp_b"]),
    ],
    ids=["canvas-to-none", "canvas-from-none", "card"],
)
def test_a_replace_within_the_kinds_bounds_is_accepted(
    door: _Door, kind: str, names: list[str], replacement: list[str]
):
    created = _create_of_kind(door, kind, names, latest=True)

    resp = door.replace(created["id"], replacement, token=created["write_token"])

    assert resp.status_code == 200, resp.json()


def test_a_replace_of_a_card_share_with_no_card_is_refused(door: _Door):
    created = door.share(["cmp_a"], latest=True).json()

    resp = door.replace(created["id"], [], token=created["write_token"])

    _assert_refused(resp, status=400, code="request_invalid")
    assert door.shown(created["id"])["slots"] == [{"slot": 1, "card": "cmp_a"}]


def test_a_read_carries_the_stored_record_and_never_the_token(door: _Door):
    created = door.share(["cmp_a"], latest=False, title="A figure").json()

    resp = door.read(created["id"])

    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == "*"
    body = resp.json()
    assert created["write_token"] not in resp.text
    assert body["kind"] == "card"
    assert (body["mode"], body["title"], body["revision"]) == ("snapshot", "A figure", 1)
    assert body["payload"] is None
    assert body["slots"] == [
        {
            "slot": 1,
            "card": {
                "component_id": door.cards["cmp_a"],
                "revision": 1,
                "frame": {
                    "spec_id": "spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
                    "content_version": "cv_f4a81c22d9075e3ba61c2ee98f83b405",
                },
            },
            "data_url": created["data_urls"][0],
        }
    ]
    datetime.fromisoformat(body["created_at"])


@pytest.mark.parametrize(
    ("kind", "names", "latest", "payload"),
    [
        ("canvas", ["cmp_a", "cmp_b"], True, {"widgets": [{"id": "w1", "slot": 0}]}),
        ("canvas", [], False, {"widgets": [{"id": "w1", "value": 3}]}),
        ("search", [], True, {"query": "aid to Kenya", "parts": []}),
        ("conversation", [], False, [{"role": "user", "text": "aid"}]),
        (
            "conversation",
            ["cmp_a", "cmp_b"],
            False,
            {"messages": [{"role": "user", "text": "aid"}], "widgets": [{"id": "w1", "slot": 0}]},
        ),
    ],
    ids=["canvas-live", "canvas-without-slots", "search", "conversation", "conversation-slotted"],
)
def test_a_create_stores_its_kind_and_payload_and_reads_them_back(
    door: _Door, kind: str, names: list[str], latest: bool, payload: object
):
    resp = door.client.post(
        "/api/presentation/shares",
        json={
            "cards": [{"component_id": door.cards[name], "revision": 1} for name in names],
            "latest": latest,
            "kind": kind,
            "payload": payload,
        },
        headers=_HEADERS,
    )

    assert resp.status_code == 201, resp.json()
    body = door.read(resp.json()["id"]).json()
    assert (body["kind"], body["payload"], len(body["slots"])) == (kind, payload, len(names))


_GONE = "cv_" + "d" * 32
_KEPT = "cv_" + "e" * 32


def _checked_by(door: _Door, monkeypatch: pytest.MonkeyPatch, store: str) -> Any:
    """Withdraw `_GONE`, and give the door a dataset store to read that from: none, one that
    `fails` or one that `reads`."""

    def withdrawn(tx, references):
        if store == "fails":
            raise ConnectionError("the datasets database is down")
        return references & {_GONE, ("spec_" + "a" * 32, "ocv_" + "d" * 32)}

    monkeypatch.setattr(shares_operations, "withdrawn_among", withdrawn)
    state, slot = door.client.app.state, shares_operations.SHARES_DEPS_SLOT.name
    dataset_store = None if store == "none" else _CountingDatasetStore()
    setattr(state, slot, replace(getattr(state, slot), dataset_store=dataset_store))
    return dataset_store


def _post_payload(door: _Door, payload: object, *, kind: str = "conversation", **members: object):
    body = {"cards": [], "latest": kind == "search", "kind": kind, "payload": payload}
    return door.client.post("/api/presentation/shares", json=body | members, headers=_HEADERS)


@pytest.mark.parametrize(
    ("kind", "payload", "store", "status"),
    [
        # The parts of a search share are references, each refused where its version is read.
        ("search", {"version_parts": [{"version": _GONE}], "parts": [_GONE]}, "none", 200),
        ("search", {"answer": {"version": _GONE}}, "reads", 404),
        ("conversation", {"widgets": [{"id": "w1", "frame": _GONE}]}, "reads", 200),
        ("conversation", {"widgets": [{"id": "w1", "frame": _GONE}]}, "none", 503),
        ("conversation", {"widgets": [{"id": "w1", "frame": _GONE}]}, "fails", 503),
    ],
    ids=["search-parts", "search-loose", "card", "no-store", "store-failure"],
)
def test_a_read_of_a_payload_naming_a_withdrawn_version_is_served_only_once_checked(
    door: _Door,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    payload: object,
    store: str,
    status: int,
):
    with pytest.MonkeyPatch.context() as before:
        before.setattr(shares_operations, "_require_unwithdrawn", lambda *_, **__: None)
        share_id = _post_payload(door, payload, kind=kind).json()["id"]
    dataset_store = _checked_by(door, monkeypatch, store)

    resp = door.read(share_id)

    assert resp.status_code == status, resp.json()
    if dataset_store is not None:
        # The read waits a short time for a connection, not the store's own 30 seconds.
        [deadline] = dataset_store.deadlines
        assert deadline is not None and deadline - time.monotonic() < 5
    if status != 200:
        code = {404: "frame_unavailable", 503: "service_unavailable"}[status]
        assert resp.json()["code"] == code
    elif kind == "search":
        assert resp.json()["payload"] == payload
    else:
        assert _GONE not in resp.text


def _stored_card(card_id: object, version: str = _KEPT, **members: object) -> dict[str, object]:
    frame = {"spec_id": "spec_" + "a" * 32, "content_version": version}
    return {"id": card_id, "kind": "chart", "frame": frame, "rows": [1]} | members


_SAID = [{"role": "bot", "text": "Aid rose."}]
_CLEAN = _stored_card("clean", ref={"component_id": "cmp_clean", "revision": 1})
_REPLACED = _CLEAN | {"replaced": ["cmp_drew"]}


@pytest.mark.parametrize(
    ("payload", "issues"),
    [
        (
            {"widgets": [_CLEAN, _stored_card("w1", _GONE), _stored_card(7, _GONE)]},
            [{"pointer": "/payload/widgets/1", "member": "w1"}, {"pointer": "/payload/widgets/2"}],
        ),
        (
            {
                "widgets": [
                    _stored_card("w1", frame=None, ref={"component_id": "cmp_drew", "revision": 1}),
                    _stored_card("w2", frame=None, ref={"component_id": "cmp_drew", "revision": 2}),
                ]
            },
            [{"pointer": "/payload/widgets/1", "member": "w2"}],
        ),
        ({"widgets": [_REPLACED], "messages": _SAID}, [{"pointer": "/payload"}]),
        (
            {
                "widgets": [_CLEAN],
                "messages": _SAID,
                "activity": [{"tools": [{"widgetId": "cmp_drew"}]}],
            },
            [{"pointer": "/payload"}],
        ),
        ({"widgets": [_CLEAN], "drafts": [{"version": _GONE}]}, [{"pointer": "/payload"}]),
        (
            {"widgets": [_stored_card("w1", _GONE)], "drafts": [{"version": _GONE}]},
            [{"pointer": "/payload/widgets/0", "member": "w1"}, {"pointer": "/payload"}],
        ),
        # Each is one card's fault, whatever its version.
        (
            {
                "widgets": [
                    _CLEAN,
                    _stored_card("w1", ref={"component_id": "cmp_removed"}),
                    _stored_card("w2", "ocv_" + "d" * 32),
                ]
            },
            [
                {"pointer": "/payload/widgets/1", "member": "w1"},
                {"pointer": "/payload/widgets/2", "member": "w2"},
            ],
        ),
        # Without the assistant's words, nothing the page once showed is left in it.
        ({"widgets": [_REPLACED]}, None),
        ({"widgets": [_CLEAN], "messages": _SAID}, None),
    ],
    ids=[
        "frame",
        "component-revision",
        "replaced",
        "made-by-a-step",
        "loose",
        "card-and-loose",
        "component-removed-and-computed-frame",
        "replaced-without-words",
        "clean",
    ],
)
def test_a_create_refuses_a_payload_showing_withdrawn_data_and_points_at_it(
    door: _Door, monkeypatch: pytest.MonkeyPatch, payload: object, issues: list[dict] | None
):
    """The second revision of `cmp_drew` drew `_GONE`, and an operator withdrew `cmp_removed`."""

    def drawn(self, cards):
        return {card: {_GONE} for card in cards if card in {("cmp_drew", 2), ("cmp_drew", None)}}

    def removed(self, component_ids):
        return component_ids & {"cmp_removed"}

    monkeypatch.setattr(LiveShareStore, "card_versions", drawn)
    monkeypatch.setattr(LiveShareStore, "removed_components", removed)
    _checked_by(door, monkeypatch, "reads")

    resp = _post_payload(door, payload)

    if issues is None:
        assert resp.status_code == 201, resp.json()
        return
    body = _assert_refused(resp, status=404, code="frame_unavailable")
    assert (body["cause"]["code"], body["retryable"]) == ("revoked", False)
    assert body["retry_mode"] == "do_not_retry"
    assert body["issues"] == issues


@pytest.mark.parametrize(
    ("store", "status", "code"),
    [
        ("reads", 404, "frame_unavailable"),
        ("fails", 503, "service_unavailable"),
        ("none", 503, "service_unavailable"),
        ("components-fail", 503, "service_unavailable"),
    ],
)
def test_a_create_refused_over_withdrawn_data_stores_pins_and_spends_nothing(
    door: _Door, monkeypatch: pytest.MonkeyPatch, store: str, status: int, code: str
):
    card = _stored_card("w1", _GONE)
    if store == "components-fail":
        card = _stored_card("w1", frame=None, ref={"component_id": "cmp_drew", "revision": 2})

        def fail(self, cards):
            raise PresentationStoreUnavailable("the presentation database is down")

        monkeypatch.setattr(LiveShareStore, "card_versions", fail)
    _checked_by(door, monkeypatch, store)
    monkeypatch.setattr(LiveShareStore, "create_share", lambda *_, **__: pytest.fail("stored"))
    before = (door.frame_store.pins, list(door.allowances.held))
    slotted = [{"component_id": door.cards["cmp_a"], "revision": 1}]

    resp = _post_payload(door, {"widgets": [card]}, cards=slotted)

    body = _assert_refused(resp, status=status, code=code)
    assert body["retryable"] is (status == 503)
    assert (door.frame_store.pins, door.allowances.held) == before


def test_a_replayed_create_answers_its_share_after_its_data_was_withdrawn(
    door: _Door, monkeypatch: pytest.MonkeyPatch
):
    token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
    payload = {"widgets": [_stored_card("w1", _GONE)]}
    dataset_store = _checked_by(door, monkeypatch, "reads")
    with pytest.MonkeyPatch.context() as before:
        before.setattr(shares_operations, "withdrawn_among", lambda tx, references: set())
        first = _post_payload(door, payload, write_token=token)
    reads = dataset_store.transactions

    again = _post_payload(door, payload, write_token=token)

    assert (first.status_code, again.status_code) == (201, 201)
    assert again.json() == first.json()
    assert dataset_store.transactions == reads == 1
    _assert_refused(_post_payload(door, payload), status=404, code="frame_unavailable")


def test_a_conversation_snapshot_with_cards_pins_each_frame_and_serves_each_slot(
    door: _Door, frame_ref: FrameRef
):
    created = _create_of_kind(door, "conversation", ["cmp_a", "cmp_b"], latest=False)

    assert set(door.frame_store.pins) == {
        (frame_ref, door.cards["cmp_a"]),
        (frame_ref, door.cards["cmp_b"]),
    }
    for slot in (1, 2):
        resp = door.client.get(f"/api/presentation/shares/{created['id']}/slots/{slot}/data")
        assert resp.status_code == 200, resp.json()


@pytest.mark.parametrize("latest", [True, False], ids=["live", "snapshot"])
def test_a_create_pins_the_frame_each_card_draws(door: _Door, frame_ref: FrameRef, latest: bool):
    resp = door.share(["cmp_a", "cmp_b", "cmp_a"], latest=latest, kind="canvas")

    assert resp.status_code == 201
    assert set(door.frame_store.pins) == {
        (frame_ref, door.cards["cmp_a"]),
        (frame_ref, door.cards["cmp_b"]),
    }


def test_a_replace_pins_the_cards_the_share_did_not_show(door: _Door, frame_ref: FrameRef):
    created = door.share(["cmp_a"], latest=True, kind="canvas").json()
    door.frame_store._pins.clear()

    door.replace(created["id"], ["cmp_a", "cmp_b"], token=created["write_token"])

    assert door.frame_store.pins == ((frame_ref, door.cards["cmp_b"]),)


class _CopyingFrameStore(FakeFrameStore):
    """Pins each card's frame as an artifact of its own through `copy_to_pinned`, spending from
    `ledger`, so distinct cards make distinct copies and a card pinned before makes none.
    `callers` lists the caller each pin named."""

    def __init__(self, ledger: LiveAllowanceLedger) -> None:
        super().__init__()
        self.put(resolved_frame=malaria_ethiopia_resolved_frame())
        self.ledger = ledger
        self.artifacts = FakeArtifactStore()
        self.callers: list[Caller | None] = []

    def pin(self, *, frame_ref: FrameRef, component_id: str, caller: Caller | None = None) -> bool:
        self.callers.append(caller)
        stored = self.artifacts.put(component_id.encode(), tier=Tier.working)
        if stored.digest not in self.artifacts.list(tier=Tier.pinned):
            copy_to_pinned(
                self.artifacts,
                stored.digest,
                source=(stored.bucket, stored.object_name),
                allowances=self.ledger,
                caller=caller,
                clock=lambda: datetime.now(UTC),
            )
        return super().pin(frame_ref=frame_ref, component_id=component_id)


@pytest.mark.parametrize(
    ("limit", "status", "code", "retryable"),
    [
        (AllowanceKind.pin, 429, "allowance_exhausted", False),
        (AllowanceKind.open_pin_budget, 503, "service_unavailable", True),
        (AllowanceKind.pin_budget, 503, "service_unavailable", True),
    ],
    ids=["caller-allowance", "open-budget", "daily-budget"],
)
def test_replacing_a_share_with_new_cards_spends_a_pin_unit_per_copy_until_refused(
    release_registry: FakeReleaseRegistry,
    limit: AllowanceKind,
    status: int,
    code: str,
    retryable: bool,
):
    """Each replace pins one card not pinned before. The fourth copy finds three units spent and
    is refused, and a replace back to a card pinned already spends nothing and succeeds."""
    ledger = LiveAllowanceLedger(
        store=FakeVersionRecordDatasetStore(),
        limits={
            AllowanceKind.pin_budget: 500,
            AllowanceKind.open_pin_budget: 500,
            AllowanceKind.pin: 500,
        }
        | {limit: 3},
    )
    frame_store = _CopyingFrameStore(ledger)
    surface = presentation_surface(
        frame_store=frame_store,
        revision_store=FakeRevisionStore(),
        release_registry=release_registry,
        share_store=LiveShareStore(store=FakePresentationStore()),
        check_frame=none_withdrawn,
        allowances=Allowances(limit=50),
        caller_settings=CallerSettings(caller_hmac_key=SecretStr(_HMAC_KEY)),
    )
    with TestClient(create_app([surface]), raise_server_exceptions=False) as client:
        door = _Door(client, share_store=None, allowances=None, frame_store=frame_store)
        created = door.share(["cmp_a"], latest=True).json()
        token = created["write_token"]
        replaced = [door.replace(created["id"], [name], token=token) for name in ("cmp_b", "cmp_c")]
        refused = door.replace(created["id"], ["cmp_d"], token=token)
        back = door.replace(created["id"], ["cmp_a"], token=token)
        snapshot = client.post(
            f"/api/presentation/shares/{created['id']}/snapshot",
            headers=_HEADERS | {_TOKEN_HEADER: token},
        )

    assert [resp.status_code for resp in replaced] == [200, 200]
    body = _assert_refused(refused, status=status, code=code)
    assert body["retryable"] is retryable
    assert refused.headers["retry-after"].isdigit()
    assert (back.status_code, snapshot.status_code) == (200, 200)
    with ledger._store.transaction() as tx:
        counts = tx.fetch_all("SELECT kind, count FROM datasets.caller_allowance")
    assert {row["kind"]: row["count"] for row in counts}[limit.value] == 3
    caller_key = address_key(_ADDRESS, hmac_key=_HMAC_KEY)
    assert {caller.key if caller else None for caller in frame_store.callers} == {caller_key}


def test_a_create_spends_one_share_allowance_unit_of_the_forwarded_caller(door: _Door):
    door.share(["cmp_a"], latest=True)

    assert door.allowances.spent == [
        (address_key(_ADDRESS, hmac_key=_HMAC_KEY), AllowanceKind.share)
    ]


def test_a_spent_allowance_refuses_429_with_retry_after_and_stores_nothing(door: _Door):
    door.allowances.limit = 1
    door.share(["cmp_a"], latest=True)
    door.frame_store._pins.clear()

    resp = door.share(["cmp_b"], latest=True)

    body = _assert_refused(resp, status=429, code="allowance_exhausted")
    assert body["retryable"] is False
    assert int(resp.headers["retry-after"]) >= 1
    assert door.frame_store.pins == ()


@pytest.mark.parametrize("route", ["share-create", "card-create"])
def test_a_write_whose_caller_cannot_be_named_refuses_500_internal_error(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
):
    """Without `DFO_CALLER_HMAC_KEY` no caller can be named, a deployment fault a retry does not
    clear, so a share or card create answers non-retryable `internal_error`, as Datasets does."""
    monkeypatch.delenv("DFO_CALLER_HMAC_KEY", raising=False)
    allowances = Allowances(limit=50)
    with _client(
        release_registry,
        frame_store,
        share_store=LiveShareStore(store=FakePresentationStore()),
        allowances=allowances,
        principals=_PRINCIPALS,
        caller_settings=CallerSettings(),
    ) as client:
        if route == "share-create":
            body = {"cards": [{"component_id": "cmp_unnamed", "revision": 1}], "latest": True}
            resp = client.post("/api/presentation/shares", json=body, headers=_HEADERS)
        else:
            resp = client.post(
                "/api/presentation/components", json=_card_body("Card"), headers=_HEADERS
            )

    body = _assert_refused(resp, status=500, code="internal_error")
    assert body["retryable"] is False
    assert allowances.held == []


def test_replace_and_delete_spend_no_allowance(door: _Door):
    created = door.share(["cmp_a"], latest=True).json()
    door.allowances.limit = 1

    assert door.replace(created["id"], ["cmp_b"], token=created["write_token"]).status_code == 200
    assert door.unshare(created["id"], token=created["write_token"]).status_code == 204
    assert len(door.allowances.spent) == 1


@pytest.mark.parametrize(
    ("count", "latest", "status"),
    [(20, True, 201), (21, True, 400), (21, False, 201)],
    ids=["live-at-the-limit", "live-past-the-limit", "snapshot-past-the-live-limit"],
)
def test_a_live_create_takes_at_most_twenty_data_cards(
    door: _Door, count: int, latest: bool, status: int
):
    resp = door.share(["cmp_a"] * count, latest=latest, kind="canvas")

    assert resp.status_code == status, resp.json()
    if status == 400:
        _assert_refused(resp, status=400, code="request_invalid")
        assert door.allowances.spent == []


def test_a_replace_of_a_live_share_takes_at_most_twenty_data_cards(door: _Door):
    created = door.share(["cmp_a"], latest=True, kind="canvas").json()

    past = door.replace(created["id"], ["cmp_b"] * 21, token=created["write_token"])
    at = door.replace(created["id"], ["cmp_b"] * 20, token=created["write_token"])

    _assert_refused(past, status=400, code="request_invalid")
    assert at.status_code == 200, at.json()


def _card_body(title: str) -> dict[str, object]:
    return {
        "intent": {
            "type": "line_chart",
            "frame_ref": {
                "spec_id": "spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
                "content_version": "cv_f4a81c22d9075e3ba61c2ee98f83b405",
            },
            "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
            "title": title,
        }
    }


def test_a_card_create_and_revise_each_spend_one_card_unit_of_the_forwarded_caller(door: _Door):
    caller = address_key(_ADDRESS, hmac_key=_HMAC_KEY)
    created = door.client.post(
        "/api/presentation/components", json=_card_body("Card"), headers=_HEADERS
    ).json()

    revised = door.client.patch(
        f"/api/presentation/components/{created['component_id']}",
        json={"intent": {"title": "Card, revised"}},
        headers={**_HEADERS, _TOKEN_HEADER: created["write_token"]},
    )

    assert revised.status_code == 200, revised.json()
    # The five fixture cards, this create and its revision.
    assert door.allowances.cards == [(caller, AllowanceKind.card)] * 7
    assert door.allowances.spent == []


def test_a_spent_card_allowance_refuses_create_and_revise_429_with_retry_after(door: _Door):
    created = door.client.post(
        "/api/presentation/components", json=_card_body("Card"), headers=_HEADERS
    ).json()
    door.allowances.limit = len(door.allowances.cards)

    create = door.client.post(
        "/api/presentation/components", json=_card_body("Another"), headers=_HEADERS
    )
    revise = door.client.patch(
        f"/api/presentation/components/{created['component_id']}",
        json={"intent": {"title": "Card, revised"}},
        headers={**_HEADERS, _TOKEN_HEADER: created["write_token"]},
    )

    with bound_registry_endpoint("presentation.write"):
        registered = registered_status("allowance_exhausted")
    for resp in (create, revise):
        body = _assert_refused(resp, status=registered, code="allowance_exhausted")
        assert body["retryable"] is False
        assert int(resp.headers["retry-after"]) >= 1


def test_a_card_create_retried_with_its_token_spends_one_unit(door: _Door):
    held = len(door.allowances.cards)
    body = {**_card_body("Card"), "write_token": mint_write_token(prefix="cmw_")}

    first = door.client.post("/api/presentation/components", json=body, headers=_HEADERS)
    retried = door.client.post("/api/presentation/components", json=body, headers=_HEADERS)

    assert (first.status_code, retried.status_code) == (201, 201)
    assert retried.json()["component_id"] == first.json()["component_id"]
    assert len(door.allowances.cards) == held + 1


def test_a_refused_card_write_gives_its_unit_back(door: _Door):
    held = len(door.allowances.cards)

    resp = door.client.post(
        "/api/presentation/components", json={"intent": {"type": "no_such_card"}}, headers=_HEADERS
    )

    assert resp.status_code == 400, resp.json()
    assert len(door.allowances.cards) == held


def test_a_card_write_under_the_publish_principal_spends_nothing(
    release_registry: FakeReleaseRegistry, frame_store: FakeFrameStore
):
    allowances = Allowances(limit=50)
    surface = presentation_surface(
        frame_store=frame_store,
        revision_store=FakeRevisionStore(),
        release_registry=release_registry,
        share_store=LiveShareStore(store=FakePresentationStore()),
        check_frame=none_withdrawn,
        allowances=allowances,
        caller_settings=CallerSettings(caller_hmac_key=SecretStr(_HMAC_KEY)),
        principals=Principals(
            header="x-dfo-principal",
            secrets=(("ai-publish", Grant.publish), ("site-pin", Grant.pin)),
        ),
    )
    with TestClient(create_app([surface]), raise_server_exceptions=False) as client:
        published = client.post(
            "/api/presentation/components",
            json=_card_body("Card"),
            headers={"x-dfo-principal": "ai-publish"},
        )
        pinned = client.post(
            "/api/presentation/components",
            json=_card_body("Card"),
            headers={**_HEADERS, "x-dfo-principal": "site-pin"},
        )

    assert (published.status_code, pinned.status_code) == (201, 201)
    assert allowances.cards == [(address_key(_ADDRESS, hmac_key=_HMAC_KEY), AllowanceKind.card)]


@pytest.mark.parametrize(
    "body",
    [
        {"cards": [{"component_id": "cmp_x", "revision": 1}]},
        {"cards": [{"component_id": "cmp_x", "revision": 1}], "latest": "true"},
        {"cards": [], "latest": True},
        {"cards": [{"component_id": "cmp_x", "revision": 1}] * 2, "latest": True, "kind": "card"},
        {"cards": [{"component_id": "cmp_x", "revision": 0}], "latest": True},
        {"cards": [{"component_id": "cmp_x", "revision": 1}], "latest": True, "style": "x"},
        {"cards": [{"component_id": "cmp_x", "revision": 1}], "latest": True, "kind": "search"},
        {"latest": True, "kind": "deck"},
        {"latest": True, "kind": "conversation"},
    ],
    ids=[
        "latest-missing",
        "latest-not-a-boolean",
        "no-cards",
        "card-kind-with-two-cards",
        "revision-zero",
        "unknown-field",
        "search-with-cards",
        "unknown-kind",
        "live-conversation",
    ],
)
def test_a_malformed_create_refuses_request_invalid_and_spends_nothing(door: _Door, body: dict):
    resp = door.client.post("/api/presentation/shares", json=body, headers=_HEADERS)

    _assert_refused(resp, status=400, code="request_invalid")
    assert door.allowances.spent == []


@pytest.mark.parametrize(
    "payload",
    ["x" * MAX_SHARE_PAYLOAD_BYTES, [0.00001, "x" * (MAX_SHARE_PAYLOAD_BYTES - len('[1e-05,""]'))]],
    ids=["text", "number-at-its-stored-length"],
)
def test_an_oversize_payload_refuses_payload_too_large_and_spends_nothing(
    door: _Door, payload: object
):
    body = {"latest": False, "kind": "search", "payload": payload}
    resp = door.client.post("/api/presentation/shares", json=body, headers=_HEADERS)

    _assert_refused(resp, status=413, code="payload_too_large")
    assert door.allowances.spent == []


@pytest.mark.parametrize(
    "payload", ["NaN", "Infinity", '{"rows": [1, -Infinity]}'], ids=["nan", "infinity", "nested"]
)
def test_a_payload_holding_nan_or_infinity_refuses_request_invalid_before_any_pin(
    door: _Door, payload: str
):
    """Python's JSON parser reads NaN and Infinity, which jsonb refuses, so the create refuses
    them as invalid before it spends or pins anything."""
    door.frame_store._pins.clear()
    body = (
        f'{{"cards": [{{"component_id": "{door.cards["cmp_a"]}", "revision": 1}}], '
        f'"latest": true, "payload": {payload}}}'
    )

    resp = door.client.post(
        "/api/presentation/shares",
        content=body.encode(),
        headers={**_HEADERS, "content-type": "application/json"},
    )

    problem = _assert_refused(resp, status=400, code="request_invalid")
    assert problem["pointer"] == "/payload"
    assert door.allowances.spent == []
    assert door.frame_store.pins == ()


def test_a_card_the_store_lacks_refuses_not_found_and_spends_nothing(door: _Door):
    resp = door.client.post(
        "/api/presentation/shares",
        json={"cards": [{"component_id": "cmp_missing", "revision": 1}], "latest": True},
        headers=_HEADERS,
    )

    _assert_refused(resp, status=404, code="not_found")
    assert door.allowances.spent == []


def test_a_create_with_no_nameable_caller_refuses_and_spends_nothing(door: _Door):
    resp = door.client.post(
        "/api/presentation/shares",
        json={"cards": [{"component_id": door.cards["cmp_a"], "revision": 1}], "latest": True},
    )

    _assert_refused(resp, status=500, code="internal_error")
    assert door.allowances.spent == []


def test_a_share_kept_from_the_website_reads_and_refuses_every_token(door: _Door):
    imported = LiveShareStore(
        store=door.share_store._store, mint_id=lambda: "k3Qx8vTa"
    ).create_share(
        kind="card",
        mode="live",
        title="Imported",
        write_token_sha256=None,
        cards=[ShareCard(component_id=door.cards["cmp_a"], revision=1, frame=None)],
        renderings={},
    )

    resp = door.read(imported.id)

    assert resp.status_code == 200
    assert resp.json()["id"] == "k3Qx8vTa"
    assert resp.json()["slots"][0]["card"]["frame"] is None
    _assert_refused(
        door.unshare("k3Qx8vTa", token=mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)),
        status=403,
        code="write_token_invalid",
    )
    # Ids are case-sensitive.
    _assert_refused(door.read("K3QX8VTA"), status=404, code="not_found")


def _import_body(door: _Door, *, token: str | None, **changes: object) -> dict[str, object]:
    """A website share as its export line states it, less the id, with the digest of `token`."""
    body: dict[str, object] = {
        "kind": "card",
        "mode": "live",
        "owner": "user_1" if token is not None else None,
        "created_at": "2026-09-01T10:00:00.000001Z",
        "title": "Imported",
        "slots": [{"component_id": door.cards["cmp_a"], "revision": 1, "frame": None}],
        "payload": {"held": True},
        "write_token_sha256": (
            hashlib.sha256(token.encode()).hexdigest() if token is not None else None
        ),
    }
    return body | changes


def _stored(read) -> tuple[int, object]:
    """A share read's status and body, or its refusal's code."""
    return read.status_code, read.json() if read.status_code == 200 else read.json()["code"]


def test_an_import_answers_201_then_200_and_the_websites_token_changes_the_share(door: _Door):
    token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
    body = _import_body(door, token=token)
    door.frame_store._pins.clear()

    first = door.import_share("k3Qx8vTa", body)
    pinned = door.frame_store.pins
    # The first import wins: a re-run stating another title finds it and pins nothing.
    again = door.import_share("k3Qx8vTa", body | {"title": "Changed"})

    assert (first.status_code, first.json()) == (201, {"id": "k3Qx8vTa", "imported": True})
    assert (again.status_code, again.json()) == (200, {"id": "k3Qx8vTa", "imported": False})
    assert door.frame_store.pins == pinned
    read = door.read("k3Qx8vTa").json()
    assert (read["kind"], read["mode"], read["title"], read["payload"], read["revision"]) == (
        "card",
        "live",
        "Imported",
        {"held": True},
        1,
    )
    assert read["created_at"] == "2026-09-01T10:00:00.000001+00:00"
    assert [pin[1] for pin in door.frame_store.pins] == [door.cards["cmp_a"]]
    assert door.allowances.spent == []
    assert door.replace("k3Qx8vTa", ["cmp_b"], token=token).status_code == 200


@pytest.mark.parametrize(
    ("principals", "presented", "status"),
    [
        (_PRINCIPALS, _IMPORT_PRINCIPAL, 201),
        (_PRINCIPALS, None, 403),
        (_PRINCIPALS, "wrong", 403),
        (_PRINCIPALS, "ai-publish", 403),
        (None, _IMPORT_PRINCIPAL, 403),
        (Principals(header=_PRINCIPAL_HEADER, secrets=(("", Grant.share_import),)), "", 403),
    ],
    ids=["right", "none", "wrong", "other-grant", "unset", "empty"],
)
def test_the_import_admits_its_principal_alone(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    principals: Principals | None,
    presented: str | None,
    status: int,
):
    with _serving(release_registry, frame_store, principals=principals) as served:
        resp = served.import_share(
            "k3Qx8vTa", _import_body(served, token=None), principal=presented
        )
        read = served.read("k3Qx8vTa")

    if status == 201:
        assert resp.status_code == 201, resp.json()
        assert read.status_code == 200
    else:
        _assert_refused(resp, status=403, code="share_import_not_permitted")
        _assert_refused(read, status=404, code="not_found")


@pytest.mark.parametrize(
    ("held", "changes", "status", "code"),
    [
        ("made-here", {}, 409, "share_id_taken"),
        ("other-digest", {}, 409, "share_id_taken"),
        ("guest", {}, 409, "share_id_taken"),
        ("digest-elsewhere", {}, 409, "share_id_taken"),
        (None, {"owner": None}, 400, "request_invalid"),
        (None, {"write_token_sha256": "A" * 64}, 400, "request_invalid"),
        (None, {"id": "k3Qx8vTa"}, 400, "request_invalid"),
        (
            None,
            {"slots": [{"component_id": "cmp_missing", "revision": 1, "frame": None}]},
            404,
            "not_found",
        ),
        (None, "note", 400, "request_invalid"),
    ],
    ids=[
        "id-holds-a-share-made-here",
        "id-holds-it-under-another-digest",
        "id-holds-it-with-no-digest",
        "digest-held-by-another-share",
        "digest-without-owner",
        "uppercase-digest",
        "id-in-the-body",
        "unknown-card",
        "slot-drawing-no-frame",
    ],
)
def test_an_import_it_cannot_place_is_refused_and_changes_nothing(
    door: _Door, held: str | None, changes: dict[str, object] | str, status: int, code: str
):
    token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
    if held == "made-here":
        LiveShareStore(store=door.share_store._store, mint_id=lambda: "k3Qx8vTa").create_share(
            kind="card", mode="live", title=None, write_token_sha256=None, cards=[], renderings={}
        )
    elif held == "other-digest":
        other = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
        assert door.import_share("k3Qx8vTa", _import_body(door, token=other)).status_code == 201
    elif held == "guest":
        assert door.import_share("k3Qx8vTa", _import_body(door, token=None)).status_code == 201
    elif held == "digest-elsewhere":
        assert door.import_share("Zz9yXw8v", _import_body(door, token=token)).status_code == 201
    before = _stored(door.read("k3Qx8vTa"))
    if changes == "note":
        note = door.client.post(
            "/api/presentation/components",
            json={"intent": {"type": "note_narration", "text": "Aid rose."}},
            headers=_HEADERS,
        ).json()["component_id"]
        changes = {"slots": [{"component_id": note, "revision": 1, "frame": None}]}
    assert isinstance(changes, dict)
    door.frame_store._pins.clear()

    resp = door.import_share("k3Qx8vTa", _import_body(door, token=token, **changes))

    problem = _assert_refused(resp, status=status, code=code)
    if held is None and changes.get("slots") and code == "request_invalid":
        assert problem["pointer"] == "/slots/0/frame"
    assert _stored(door.read("k3Qx8vTa")) == before
    assert door.frame_store.pins == ()


@pytest.mark.parametrize("share_id", ["k3Qx8vT", "k3Qx8vTa9", "k3Qx-vTa"])
def test_a_malformed_share_id_refuses_request_invalid(door: _Door, share_id: str):
    _assert_refused(door.read(share_id), status=400, code="request_invalid")


def _sample(
    door: _Door,
    *,
    principal: str | None = _VERIFY_PRINCIPAL,
    query: dict[str, str | int] | None = None,
):
    return door.client.get(
        "/api/presentation/share-sample",
        params=query or {},
        headers={_PRINCIPAL_HEADER: principal} if principal is not None else {},
    )


def test_a_share_sample_states_each_live_share_and_nothing_about_its_owner(door: _Door):
    door.import_share("k3Qx8vTa", _import_body(door, token=None))
    door.import_share(
        "m7Rp2wQz",
        _import_body(door, token=None, created_at="2026-10-01T00:00:00Z", mode="snapshot"),
    )
    made = door.share(["cmp_a", "cmp_b"], latest=True, kind="canvas").json()
    door.replace(made["id"], ["cmp_c"], token=made["write_token"])
    gone = door.share(["cmp_d"], latest=True).json()
    door.unshare(gone["id"], token=gone["write_token"])

    resp = _sample(door)
    early = _sample(door, query={"created_before": "2026-10-01T00:00:00Z"})
    window = _sample(
        door,
        query={
            "created_after": "2026-10-01T00:00:00+00:00",
            "created_before": "2026-11-01T00:00:00Z",
        },
    )
    capped = _sample(door, query={"limit": 1})

    assert resp.status_code == 200, resp.json()
    assert resp.headers["cache-control"] == "no-store"
    shares = {share["share_id"]: share for share in resp.json()["shares"]}
    assert set(shares) == {"k3Qx8vTa", "m7Rp2wQz", made["id"]}
    assert shares["m7Rp2wQz"] == {
        "share_id": "m7Rp2wQz",
        "kind": "card",
        "mode": "snapshot",
        "created_at": "2026-10-01T00:00:00+00:00",
        "slots": 1,
    }
    # A replace with fewer cards leaves slot 2 empty.
    assert shares[made["id"]]["slots"] == 1
    assert [share["share_id"] for share in early.json()["shares"]] == ["k3Qx8vTa"]
    assert [share["share_id"] for share in window.json()["shares"]] == ["m7Rp2wQz"]
    assert len(capped.json()["shares"]) == 1


@pytest.mark.parametrize(
    "presented",
    [None, "wrong", _IMPORT_PRINCIPAL, "ai-publish", _REFRESH_PRINCIPAL],
    ids=lambda p: str(p),
)
def test_a_share_sample_admits_the_verify_principal_alone(door: _Door, presented: str | None):
    door.share(["cmp_a"], latest=True)

    _assert_refused(_sample(door, principal=presented), status=403, code="verify_not_permitted")


@pytest.mark.parametrize(
    "query",
    [
        {"limit": 501},
        {"limit": 0},
        {"created_after": "2026-10-01T00:00:00"},
        {"created_before": "yesterday"},
    ],
    ids=["over-the-cap", "zero", "no-offset", "not-a-timestamp"],
)
def test_a_share_sample_past_its_cap_or_off_the_timestamp_grammar_refuses(
    door: _Door, query: dict[str, str | int]
):
    _assert_refused(_sample(door, query=query), status=400, code="request_invalid")


@pytest.mark.parametrize("by", ["owner", "operator"])
def test_a_deleted_share_answers_not_found_on_every_route_but_its_holders_delete(
    door: _Door, by: str
):
    """A retried delete by the token's holder answers 204 again, so a lost 204 is safe to
    retry; any other delete of the taken-down share answers as a share that never was. The
    operator's `take-down-share` leaves the share as the owner's delete does."""
    created = door.share(["cmp_a"], latest=True).json()
    share_id, token = created["id"], created["write_token"]
    other = door.share(["cmp_b"], latest=True).json()
    if by == "owner":
        assert door.unshare(share_id, token=token).status_code == 204
    else:
        references.run_take_down_share(share_store=door.share_store, share_id=share_id)

    _assert_refused(door.read(share_id), status=404, code="not_found")
    _assert_refused(door.replace(share_id, ["cmp_b"], token=token), status=404, code="not_found")
    assert door.unshare(share_id, token=token).status_code == 204
    _assert_refused(
        door.unshare(share_id, token=other["write_token"]), status=404, code="not_found"
    )
    _assert_refused(door.unshare(share_id, token=None), status=404, code="not_found")
    _assert_refused(door.unshare("Zz9yXw8v", token=token), status=404, code="not_found")


def test_a_surface_over_test_doubles_without_a_share_store_mounts_no_share_route(
    release_registry: FakeReleaseRegistry, frame_store: FakeFrameStore
):
    surface = presentation_surface(
        frame_store=frame_store,
        revision_store=FakeRevisionStore(),
        release_registry=release_registry,
    )

    assert "presentation.shares" not in surface.registry_endpoints.values()
    assert not [r for r in surface.router.routes if isinstance(r, APIRoute) and "/shares" in r.path]


def test_a_frame_store_the_door_builds_pins_through_the_door_s_ledger(
    monkeypatch: pytest.MonkeyPatch, frame_store: FakeFrameStore
):
    allowances = Allowances(limit=50)
    given: list[object] = []

    class _Graph:
        def close(self) -> None:
            pass

    def built(*, settings, allowances):
        given.append(allowances)
        return LiveFrames(
            frame_store=frame_store,
            unmetered_frame_store=frame_store,
            graph=_Graph(),
            snapshot_reader=None,
            recipe_reader=None,
        )

    monkeypatch.setattr(shares_operations, "build_live_frame_store", built)
    monkeypatch.setattr(
        shares_operations.PresentationSettings, "from_env", classmethod(lambda cls: None)
    )
    door = build_shares_door(
        share_store=LiveShareStore(store=FakePresentationStore()),
        check_frame=none_withdrawn,
        revision_store=FakeRevisionStore(),
        dataset_store=_CountingDatasetStore(),
        allowances=allowances,
        caller=CallerSettings(caller_hmac_key=SecretStr(_HMAC_KEY)),
    )
    assert door.lifespan is not None

    async def enter() -> None:
        async with door.lifespan(FastAPI()):
            pass

    asyncio.run(enter())

    assert given == [allowances]


def test_every_share_route_handler_is_a_module_level_function():
    routes = [r for r in build_shares_door().router.routes if isinstance(r, APIRoute)]

    assert len(routes) == 10
    assert all("<locals>" not in getattr(route.endpoint, "__qualname__", "") for route in routes)


class _GatedShareStore(LiveShareStore):
    """Holds every share read until `gate` is set, counting the reads holding a thread."""

    def __init__(self) -> None:
        super().__init__(store=FakePresentationStore())
        self.gate = threading.Event()
        self.gate.set()
        self.full = threading.Event()
        self._lock = threading.Lock()
        self._held = 0

    def read_share(self, *, share_id: str) -> ShareRecord:
        with self._lock:
            self._held += 1
            if self._held == PRESENTATION_COMPONENTS_MAX_CONCURRENCY:
                self.full.set()
        try:
            assert self.gate.wait(5)
            return super().read_share(share_id=share_id)
        finally:
            with self._lock:
                self._held -= 1


@pytest.fixture
def gated(release_registry: FakeReleaseRegistry, frame_store: FakeFrameStore) -> Iterator[_Door]:
    share_store = _GatedShareStore()
    surface = presentation_surface(
        frame_store=frame_store,
        revision_store=FakeRevisionStore(),
        release_registry=release_registry,
        share_store=share_store,
        check_frame=none_withdrawn,
        allowances=Allowances(limit=50),
        caller_settings=CallerSettings(caller_hmac_key=SecretStr(_HMAC_KEY)),
    )
    with TestClient(create_app([surface]), raise_server_exceptions=False) as client:
        yield _Door(client, share_store=share_store, allowances=None, frame_store=frame_store)


def _hold_every_thread(door: _Door, share_id: str) -> list[threading.Thread]:
    """Start one read per executor thread and return once every one holds its thread."""
    store = door.share_store
    store.gate.clear()
    held = [
        threading.Thread(target=door.read, args=(share_id,))
        for _ in range(PRESENTATION_COMPONENTS_MAX_CONCURRENCY)
    ]
    for thread in held:
        thread.start()
    assert store.full.wait(5)
    return held


def test_a_read_past_the_executor_waits_for_a_thread_and_is_served(gated: _Door):
    share_id = gated.share(["cmp_a"], latest=False).json()["id"]
    held = _hold_every_thread(gated, share_id)
    answers: list[Any] = []
    waiting = threading.Thread(target=lambda: answers.append(gated.read(share_id)))
    waiting.start()
    # Long enough for the read to reach the full executor, where it used to refuse at once.
    time.sleep(0.3)
    gated.share_store.gate.set()
    for thread in (*held, waiting):
        thread.join(5)

    assert answers[0].status_code == 200, answers[0].json()


def test_a_read_that_waits_past_the_admission_wait_refuses_503(
    gated: _Door, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(shares_operations, "SHARES_ADMISSION_WAIT_SECONDS", 0.1)
    share_id = gated.share(["cmp_a"], latest=False).json()["id"]
    held = _hold_every_thread(gated, share_id)
    try:
        refused = gated.read(share_id)
    finally:
        gated.share_store.gate.set()
        for thread in held:
            thread.join(5)

    body = _assert_refused(refused, status=503, code="service_unavailable")
    assert body["retryable"] is True


_DAY = datetime(2026, 6, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    ("refusal", "detail"),
    [
        (PinUnitHeld(retry_after=10), PinUnitHeld.detail),
        (PinBudgetExhausted(limit=1, now=_DAY), PinBudgetExhausted.detail),
        (OpenPinBudgetExhausted(limit=1, now=_DAY), OpenPinBudgetExhausted.detail),
    ],
    ids=["held", "budget", "open-budget"],
)
def test_a_pin_capacity_refusal_answers_the_pin_doors_detail(refusal: Refusal, detail: str):
    spec = classify_shares_exception(refusal)

    assert (spec.status, spec.code, spec.detail) == (503, "service_unavailable", detail)


_ANSWER_DATASETS = ("spec_" + "1" * 32, "spec_" + "2" * 32)
# The version each part was drawn from, and a newer one published since.
_DRAWN = {_ANSWER_DATASETS[0]: "cv_" + "a" * 32, _ANSWER_DATASETS[1]: "cv_" + "b" * 32}
_NEWER = {_ANSWER_DATASETS[0]: "cv_" + "e" * 32, _ANSWER_DATASETS[1]: "cv_" + "f" * 32}
_CSV_SHA = {version: version[3:4] * 64 for version in (*_DRAWN.values(), *_NEWER.values())}


def _answer_body(*, latest: bool, versions: dict[str, str] | None = None) -> dict[str, object]:
    # Parts 0 and 2 fold onto one dataset, sent out of order.
    named = _DRAWN if versions is None else versions
    parts = [
        {"part_index": 2, "dataset": _ANSWER_DATASETS[0], "question": "health aid"},
        {"part_index": 1, "dataset": _ANSWER_DATASETS[1], "question": None},
        {"part_index": 0, "dataset": _ANSWER_DATASETS[0], "question": "aid"},
    ]
    for part in parts:
        if part["dataset"] in named:
            part["version"] = named[part["dataset"]]
    return {
        "kind": "search",
        "latest": latest,
        "answer": {"query": "aid to Kenya", "parts": parts},
    }


class _CountingDatasetStore:
    """A dataset store that counts its transactions. The v2 reads over it are the fakes
    `_install_answer_reads` installs."""

    def __init__(self) -> None:
        self.transactions = 0
        self.deadlines: list[float | None] = []

    @contextmanager
    def transaction(self, *, deadline: float | None = None):
        self.transactions += 1
        self.deadlines.append(deadline)
        yield object()


class _AnswerPins:
    """The frame store a snapshot of a v2 answer keeps its versions through. A pin of a
    version in `fails` keeps it, then raises."""

    def __init__(self, fails: frozenset[str] = frozenset()) -> None:
        self.kept: list[tuple[str, str, str]] = []
        self.fails = fails

    def pin(self, *, frame_ref, component_id, caller=None, holder=None):
        assert holder is not None
        self.kept.append((frame_ref.spec_id, frame_ref.content_version, holder.id))
        if frame_ref.content_version in self.fails:
            raise RuntimeError("the keep failed after its hold row")
        return True


def _record_releases(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """The (version, holder id) of each `keeping.release` the door makes."""
    released: list[tuple[str, str]] = []

    def release(store, *, version_id, holder):
        released.append((version_id, holder.id))
        return True

    monkeypatch.setattr(shares_operations.keeping, "release", release)
    return released


def _install_answer_reads(
    monkeypatch: pytest.MonkeyPatch,
    *,
    latest: dict[str, str],
    withdrawn: frozenset[str] = frozenset(),
) -> None:
    """Fake the registry and v2 version reads `search_parts` makes: every answer dataset is
    registered as a spec1 identity, each has the versions in `_DRAWN` and `_NEWER`, and those
    in `latest` have that version as their latest. The versions in `withdrawn` are taken down."""

    from dfo_apis.presentation.shares import search_parts
    from dfo_apis.stores.database import v2_versions
    from dfo_apis.stores.specs.reader import StoredDefinition

    def read_stored_definitions(tx, spec_ids):
        return set(), {
            spec_id: StoredDefinition(
                spec_id=spec_id,
                schema_version=1,
                identity={"identity_version": "spec1", "stat_var": f"dcid:{spec_id}"},
                identity_bytes=b"{}",
                identity_digest="",
            )
            for spec_id in spec_ids
        }

    def get_head(tx, dataset_id):
        return SimpleNamespace(dataset=SimpleNamespace(latest_version=latest.get(dataset_id)))

    def get_version(tx, version_id):
        owners = {v: d for table in (_DRAWN, _NEWER) for d, v in table.items()}
        if version_id not in owners:
            return None
        return SimpleNamespace(
            version_id=version_id,
            dataset_id=owners[version_id],
            expires_at=None,
            files={
                "csv": v2_versions.RecordedFile(
                    object_name="o", bytes=1, sha256=_CSV_SHA[version_id]
                )
            },
        )

    monkeypatch.setattr(search_parts, "read_stored_definitions", read_stored_definitions)
    monkeypatch.setattr(
        search_parts,
        "v2_versions",
        SimpleNamespace(
            get_head=get_head,
            get_version=get_version,
            get_withdrawal=lambda tx, version_id: version_id if version_id in withdrawn else None,
            database_now=lambda tx: _DAY,
        ),
    )


@contextmanager
def _answer_door(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    *,
    limit: int,
    answer_shares: bool = True,
) -> Iterator[tuple[_Door, _CountingDatasetStore, _AnswerPins]]:
    """A door that stores shares of a v2 answer, or with `answer_shares` false one built with
    `DFO_V2_ANSWER_SHARES` unset."""
    share_store = LiveShareStore(store=FakePresentationStore())
    allowances = Allowances(limit=limit)
    dataset_store = _CountingDatasetStore()
    pins = _AnswerPins()
    with pytest.MonkeyPatch.context() as setting:
        if answer_shares:
            setting.setenv("DFO_V2_ANSWER_SHARES", "1")
        else:
            setting.delenv("DFO_V2_ANSWER_SHARES", raising=False)
        surface = presentation_surface(
            frame_store=frame_store,
            revision_store=FakeRevisionStore(),
            release_registry=release_registry,
            share_store=share_store,
            check_frame=none_withdrawn,
            allowances=allowances,
            caller_settings=CallerSettings(caller_hmac_key=SecretStr(_HMAC_KEY)),
            principals=_PRINCIPALS,
            dataset_store=dataset_store,
        )
    with TestClient(create_app([surface]), raise_server_exceptions=False) as client:
        getattr(client.app.state, shares_operations.SHARES_DEPS_SLOT.name).slot_pins = pins
        door = _Door.__new__(_Door)
        door.client, door.share_store, door.allowances = client, share_store, allowances
        door.frame_store, door.cards = frame_store, {}
        yield door, dataset_store, pins


def _no_outbound_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any HTTP request the process sends, so a create that asks Search or a model fails."""
    import httpx

    def refuse(self, request, **kwargs):
        raise AssertionError(f"the share create sent {request.method} {request.url}")

    monkeypatch.setattr(httpx.Client, "send", refuse)
    monkeypatch.setattr(httpx.AsyncClient, "send", refuse)


def _post_answer(door: _Door, body: dict[str, object]):
    return door.client.post("/api/presentation/shares", json=body, headers=_HEADERS)


def test_an_answer_share_past_the_allowance_refuses_before_any_keep(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    _install_answer_reads(monkeypatch, latest=_DRAWN)
    with _answer_door(release_registry, frame_store, limit=0) as (door, datasets, pins):
        resp = _post_answer(door, _answer_body(latest=False))

    _assert_refused(resp, status=429, code="allowance_exhausted")
    # The validation read ran first; nothing was kept.
    assert (datasets.transactions, pins.kept) == (1, [])


def test_an_answer_share_with_a_payload_over_the_bound_keeps_and_spends_nothing(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    monkeypatch.setattr(shares_store, "MAX_SHARE_PAYLOAD_BYTES", 100)
    _install_answer_reads(monkeypatch, latest=_DRAWN)
    with _answer_door(release_registry, frame_store, limit=1) as (door, _, pins):
        for _ in range(2):  # A spent unit would refuse the second one on the allowance.
            resp = _post_answer(door, _answer_body(latest=False))
            _assert_refused(resp, status=413, code="payload_too_large")

    assert pins.kept == []


def test_a_live_answer_share_keeps_nothing_and_points_the_v1_parts_at_the_current_version(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    monkeypatch: pytest.MonkeyPatch,
):
    # The second dataset has no version yet: its version parts stand, with no v1 part.
    _install_answer_reads(monkeypatch, latest={_ANSWER_DATASETS[0]: _NEWER[_ANSWER_DATASETS[0]]})
    _no_outbound_http(monkeypatch)
    with _answer_door(release_registry, frame_store, limit=5) as (door, datasets, pins):
        resp = _post_answer(door, _answer_body(latest=True, versions={}))
        assert resp.status_code == 201, resp.json()
        payload = door.read(resp.json()["id"]).json()["payload"]

    assert (datasets.transactions, pins.kept) == (1, [])
    assert payload["identity_version"] == 2
    assert [
        (p["part_index"], p["spec_id"], p["content_version"], p["artifact_digest"], "version" in p)
        for p in payload["version_parts"]
    ] == [
        (0, _ANSWER_DATASETS[0], None, None, False),
        (1, _ANSWER_DATASETS[1], None, None, False),
        (2, _ANSWER_DATASETS[0], None, None, False),
    ]
    current = _NEWER[_ANSWER_DATASETS[0]]
    assert [
        (p["part_index"], p["spec_id"], p["content_version"], p["artifact_digest"])
        for p in payload["parts"]
    ] == [(i, _ANSWER_DATASETS[0], current, f"sha256:{_CSV_SHA[current]}") for i in (0, 2)]


def test_a_live_answer_share_over_a_withdrawn_latest_version_is_refused(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    monkeypatch: pytest.MonkeyPatch,
):
    latest = _NEWER[_ANSWER_DATASETS[0]]
    _install_answer_reads(
        monkeypatch, latest={_ANSWER_DATASETS[0]: latest}, withdrawn=frozenset({latest})
    )
    with _answer_door(release_registry, frame_store, limit=5) as (door, _, pins):
        resp = _post_answer(door, _answer_body(latest=True, versions={}))

    body = _assert_refused(resp, status=404, code="frame_unavailable")
    assert (body["cause"]["code"], pins.kept) == ("revoked", [])


def test_a_live_answer_share_points_the_v1_parts_at_the_versions_its_parts_name(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    monkeypatch: pytest.MonkeyPatch,
):
    _install_answer_reads(monkeypatch, latest=_NEWER)
    with _answer_door(release_registry, frame_store, limit=5) as (door, _, pins):
        resp = _post_answer(door, _answer_body(latest=True))
        assert resp.status_code == 201, resp.json()
        payload = door.read(resp.json()["id"]).json()["payload"]

    assert pins.kept == []
    assert [p["content_version"] for p in payload["version_parts"]] == [None, None, None]
    assert [(p["spec_id"], p["content_version"]) for p in payload["parts"]] == [
        (d, _DRAWN[d]) for d in (_ANSWER_DATASETS[0], _ANSWER_DATASETS[1], _ANSWER_DATASETS[0])
    ]


def test_a_snapshot_answer_share_keeps_the_versions_drawn_not_a_newer_one(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    _install_answer_reads(monkeypatch, latest=_NEWER)
    _no_outbound_http(monkeypatch)
    with _answer_door(release_registry, frame_store, limit=5) as (door, _, pins):
        resp = _post_answer(door, _answer_body(latest=False))
        assert resp.status_code == 201, resp.json()
        share_id = resp.json()["id"]
        shared = door.read(share_id).json()

    holder = shares_operations.answer_holder(share_id).id
    assert pins.kept == [(d, _DRAWN[d], holder) for d in _ANSWER_DATASETS]
    assert (shared["mode"], shared["title"]) == ("snapshot", "aid to Kenya")
    order = (_ANSWER_DATASETS[0], _ANSWER_DATASETS[1], _ANSWER_DATASETS[0])
    for member in ("version_parts", "parts"):
        assert [
            (p["spec_id"], p["content_version"], p["version"], p["artifact_digest"])
            for p in shared["payload"][member]
        ] == [(d, _DRAWN[d], _DRAWN[d], f"sha256:{_CSV_SHA[_DRAWN[d]]}") for d in order]


@pytest.mark.parametrize(
    ("versions", "status", "code", "pointer", "reads"),
    [
        (
            {_ANSWER_DATASETS[0]: _DRAWN[_ANSWER_DATASETS[0]]},
            409,
            "version_required",
            "/answer/parts/1/version",
            0,
        ),
        (
            {**_DRAWN, _ANSWER_DATASETS[1]: _DRAWN[_ANSWER_DATASETS[0]]},
            400,
            "request_invalid",
            "/answer/parts/1/version",
            1,
        ),
    ],
    ids=["no-version", "another-dataset-s-version"],
)
def test_a_snapshot_answer_share_refuses_a_part_without_its_own_version_spending_nothing(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    monkeypatch: pytest.MonkeyPatch,
    versions: dict[str, str],
    status: int,
    code: str,
    pointer: str,
    reads: int,
):
    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    _install_answer_reads(monkeypatch, latest=_DRAWN)
    with _answer_door(release_registry, frame_store, limit=5) as (door, datasets, pins):
        resp = _post_answer(door, _answer_body(latest=False, versions=versions))

    body = _assert_refused(resp, status=status, code=code)
    assert body["retryable"] is False
    assert pointer in (body.get("pointer") or json.dumps(body))
    if code == "version_required":
        assert f"POST /v2/datasets/{_ANSWER_DATASETS[1]}/versions" in body["detail"]
    assert (datasets.transactions, door.allowances.held, pins.kept) == (reads, [], [])


@pytest.mark.parametrize(
    "body",
    [
        {**_answer_body(latest=True), "kind": "canvas"},
        {**_answer_body(latest=True), "payload": {"query": "x"}},
    ],
    ids=["not-search", "with-payload"],
)
def test_an_answer_outside_a_search_share_without_payload_is_refused(door: _Door, body: dict):
    resp = door.client.post("/api/presentation/shares", json=body, headers=_HEADERS)

    _assert_refused(resp, status=400, code="request_invalid")


def test_a_snapshot_answer_share_whose_keep_fails_part_way_releases_every_keep_it_started(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    _install_answer_reads(monkeypatch, latest=_DRAWN)
    released = _record_releases(monkeypatch)
    failing = _DRAWN[_ANSWER_DATASETS[1]]
    with _answer_door(release_registry, frame_store, limit=5) as (door, _, pins):
        pins.fails = frozenset({failing})
        resp = _post_answer(door, _answer_body(latest=False))

    assert resp.status_code == 500
    [holder] = {kept[2] for kept in pins.kept}
    assert released == [(_DRAWN[d], holder) for d in _ANSWER_DATASETS]
    assert door.allowances.held == []


def test_a_deleted_snapshot_answer_share_releases_its_keeps(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    _install_answer_reads(monkeypatch, latest=_DRAWN)
    released = _record_releases(monkeypatch)
    with _answer_door(release_registry, frame_store, limit=5) as (door, _, _pins):
        created = _post_answer(door, _answer_body(latest=False)).json()
        assert released == []
        resp = door.client.delete(
            f"/api/presentation/shares/{created['id']}",
            headers={_TOKEN_HEADER: created["write_token"]},
        )

    assert resp.status_code == 204
    holder = shares_operations.answer_holder(created["id"]).id
    assert released == [(_DRAWN[d], holder) for d in _ANSWER_DATASETS]


def test_a_live_answer_share_refuses_a_snapshot_conversion_and_stays_live(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    monkeypatch: pytest.MonkeyPatch,
):
    _install_answer_reads(monkeypatch, latest=_DRAWN)
    with _answer_door(release_registry, frame_store, limit=5) as (door, _, pins):
        created = _post_answer(door, _answer_body(latest=True)).json()
        resp = door.client.post(
            f"/api/presentation/shares/{created['id']}/snapshot",
            headers={**_HEADERS, _TOKEN_HEADER: created["write_token"]},
        )
        shared = door.read(created["id"]).json()

    body = _assert_refused(resp, status=409, code="share_not_convertible")
    assert body["retryable"] is False
    assert (shared["mode"], shared["revision"], pins.kept) == ("live", 1, [])


def test_a_version_without_a_csv_refuses_a_share_as_expired(monkeypatch: pytest.MonkeyPatch):
    """The remedy is an expired version's, a new version, so the cause is the same."""
    from types import SimpleNamespace

    from dfo_apis.presentation.shares import search_parts

    _install_answer_reads(monkeypatch, latest=_DRAWN)
    version = SimpleNamespace(
        version_id=_DRAWN[_ANSWER_DATASETS[0]],
        dataset_id=_ANSWER_DATASETS[0],
        expires_at=None,
        files={},
    )

    part, refusal = search_parts._servable(object(), version)

    assert part is None
    assert refusal is not None and refusal.reason == "expired"


def test_only_a_derived_definition_has_no_legacy_query(monkeypatch: pytest.MonkeyPatch):
    from dfo_apis.presentation.shares import search_parts
    from dfo_apis.stores.specs.reader import StoredDefinition

    def stored(identity: dict[str, object]) -> StoredDefinition:
        return StoredDefinition(
            spec_id=_ANSWER_DATASETS[0],
            schema_version=1,
            identity=identity,
            identity_bytes=b"{}",
            identity_digest="",
            identity_version="2",
        )

    derived = {"identity_version": 2, "inputs": {"a": _ANSWER_DATASETS[1]}, "steps": []}
    assert search_parts._query(stored(derived)) is None

    def broken(document):
        raise KeyError("slots")

    monkeypatch.setattr(search_parts, "definition_plan", broken)
    with pytest.raises(KeyError):
        search_parts._query(stored({"identity_version": 2, "shape": {"kind": "stat_var"}}))
