"""The share data, history and snapshot routes: what a slot serves and how it states it, the
newest-data check window, ETags, served history with retention, and the live-to-snapshot
conversion."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
import logging
import zipfile
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, date, datetime, timedelta
from typing import Any, cast

import openpyxl
import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar.grammar import UnitRequest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import dfo_apis.presentation.reads.retention as presentation_retention
import dfo_apis.presentation.shares.slots as share_slots
import dfo_apis.presentation.wire.drawing_refusal as drawing_refusal
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal
from dfo_apis.datasets.analysis.recipes.store import StoredRecipeInvalid
from dfo_apis.datasets.render.retention import RetentionUnreadable
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.presentation.app import presentation_surface
from dfo_apis.presentation.reads.newest_frames import (
    NewestNotReady,
    NewestPending,
    NewestUnreplayable,
)
from dfo_apis.presentation.shares.door import SHARES_DEPS_SLOT
from dfo_apis.presentation.store.shares import LiveShareStore, SlotCheck
from dfo_apis.presentation.store.store_errors import PresentationStoreUnavailable
from dfo_data_tools.assembler.core.errors import ConstraintViolation, ReleaseMismatch
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable, ResolvedFrame
from dfo_data_tools.assembler.core.write_token import SHARE_WRITE_TOKEN_PREFIX, mint_write_token
from dfo_data_tools.assembler.testing.fakes import (
    FakeFrameStore,
    FakeReleaseRegistry,
    FakeRevisionStore,
)
from dfo_data_tools.assembler.testing.frames import (
    build_resolved_frame,
    malaria_ethiopia_frame_ref,
    malaria_ethiopia_rows,
)
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.telemetry.job_output import key_digest
from dfo_data_tools.platform.web.app import create_app
from tests.apis.presentation.conftest import SlowCreates
from tests.apis.presentation.shares.test_shares_door import Allowances
from tests.apis.presentation.store.conftest import FakePresentationStore, none_withdrawn

_HEADERS = {"x-forwarded-for": "203.0.113.7"}
_TOKEN = "x-dfo-write-token"
STORED = malaria_ethiopia_frame_ref()
MOVED = FrameRef(spec_id=STORED.spec_id, content_version="cv_" + "b" * 32)
_UNREADABLE = FrameRef(spec_id=STORED.spec_id, content_version="cv_" + "e" * 32)
_MOVED_BY = 1000.0
_START = datetime(2026, 10, 28, 9, 0, tzinfo=UTC)
_SITE = "https://dfo.example"


def _rendering(frame_ref: FrameRef) -> dict[str, object]:
    """The rendering `frame_ref` resolves as, which a card made on it records."""
    return {"base_content_version": frame_ref.content_version, "minting": None}


def _frame(frame_ref: FrameRef, *, moved_by: float = 0.0) -> ResolvedFrame:
    frame = build_resolved_frame(
        frame_ref=frame_ref,
        role_keys=("recipient",),
        rows=[
            {**row, "recipient": "country/ETH", "value": row["value"] + moved_by}
            for row in malaria_ethiopia_rows()
        ],
        labels={"country/ETH": "Ethiopia"},
        retrieved_on=date(2026, 10, 6),
    )
    return dataclasses.replace(frame, rendering=_rendering(frame_ref))


class _Newest:
    """`NewestFrames` answering `answer`: `None` for the frame asked about, a frame, a
    `NewestPending`, or an exception to raise. Records every frame asked about and the
    rendering it was asked under, and calls `during` once, as another read arriving while the
    check runs."""

    def __init__(self) -> None:
        self.answer: FrameRef | NewestPending | NewestUnreplayable | Exception | None = None
        self.asked: list[FrameRef] = []
        self.renderings: list[Mapping[str, object] | None] = []
        self.during: Callable[[], None] | None = None

    def newest(
        self, frame: FrameRef, *, rendering: Mapping[str, object] | None
    ) -> FrameRef | NewestPending | NewestUnreplayable:
        self.asked.append(frame)
        self.renderings.append(rendering)
        if (during := self.during) is not None:
            self.during = None
            during()
        if isinstance(self.answer, Exception):
            raise self.answer
        return frame if self.answer is None else self.answer


class _Clock:
    def __init__(self) -> None:
        self.at = _START

    def __call__(self) -> datetime:
        return self.at


class _RefusingFrameStore(FakeFrameStore):
    """Raises `refusals[frame_ref]` for a frame it holds there, `_UNREADABLE` a frame that cannot
    be loaded."""

    def __init__(self) -> None:
        super().__init__()
        self.loads: list[FrameRef] = []
        self.refusals: dict[FrameRef, Exception] = {
            _UNREADABLE: FrameUnavailable(reason="missing_rendering", detail="exemplar")
        }

    def load(self, *, frame_ref: FrameRef) -> ResolvedFrame:
        self.loads.append(frame_ref)
        if frame_ref in self.refusals:
            raise self.refusals[frame_ref]
        return super().load(frame_ref=frame_ref)


class Door:
    def __init__(
        self,
        client: TestClient,
        *,
        frame_store: _RefusingFrameStore,
        newest: _Newest,
        presentation: FakePresentationStore,
    ):
        self.client = client
        self.frame_store = frame_store
        self.presentation = presentation
        self.newest = newest
        self.clock = _Clock()
        getattr(client.app.state, SHARES_DEPS_SLOT.name).now = self.clock

    def card(self, intent: dict[str, object] | None = None) -> str:
        resp = self.client.post(
            "/api/presentation/components",
            json={
                "intent": intent
                or {
                    "type": "line_chart",
                    "frame_ref": {
                        "spec_id": STORED.spec_id,
                        "content_version": STORED.content_version,
                    },
                    "select": {
                        "stat_var": "dcid:MalariaGrantDisbursements",
                        "recipient": "country/ETH",
                    },
                    "title": "Malaria grants to Ethiopia",
                }
            },
            headers=_HEADERS,
        )
        assert resp.status_code == 201, resp.json()
        return resp.json()["component_id"]

    def share(self, *component_ids: str, latest: bool, kind: str = "card") -> dict:
        resp = self.client.post(
            "/api/presentation/shares",
            json={
                "cards": [{"component_id": cid, "revision": 1} for cid in component_ids],
                "latest": latest,
                "kind": kind,
            },
            headers=_HEADERS,
        )
        assert resp.status_code == 201, resp.json()
        return resp.json()

    def data(self, share_id: str, slot: int = 1, **params: str):
        return self.client.get(
            f"/api/presentation/shares/{share_id}/slots/{slot}/data", params=params
        )

    def slot_card(self, share_id: str, slot: int = 1, *, headers: dict[str, str] | None = None):
        return self.client.get(f"/api/presentation/shares/{share_id}/slots/{slot}", headers=headers)

    def later(self, **delta: float) -> None:
        self.clock.at += timedelta(**delta)


@pytest.fixture
def door(release_registry: FakeReleaseRegistry) -> Iterator[Door]:
    yield from serve_door(release_registry, cors_origins=())


@pytest.fixture
def cors_door(release_registry: FakeReleaseRegistry) -> Iterator[Door]:
    yield from serve_door(release_registry, cors_origins=(_SITE,))


def serve_door(
    release_registry: FakeReleaseRegistry, *, cors_origins: tuple[str, ...]
) -> Iterator[Door]:
    frame_store = _RefusingFrameStore()
    frame_store.put(resolved_frame=_frame(STORED))
    frame_store.put(resolved_frame=_frame(MOVED, moved_by=_MOVED_BY))
    newest = _Newest()
    presentation = FakePresentationStore()
    surface = presentation_surface(
        frame_store=frame_store,
        revision_store=FakeRevisionStore(),
        release_registry=release_registry,
        share_store=LiveShareStore(store=presentation),
        check_frame=none_withdrawn,
        allowances=Allowances(limit=50),
        caller_settings=CallerSettings(caller_hmac_key=SecretStr("share-data-test-key")),
        newest_frames=newest,
    )
    app = create_app([surface], cors_origins=cors_origins)
    with TestClient(app, raise_server_exceptions=False, headers=_HEADERS) as client:
        yield Door(client, frame_store=frame_store, newest=newest, presentation=presentation)


def _wire(frame: FrameRef) -> dict[str, str]:
    return {"spec_id": frame.spec_id, "content_version": frame.content_version}


def _values(body: dict) -> list[float]:
    return [row["value"] for row in body["rows"]]


def stated(resp) -> tuple[str, str, str]:
    body = resp.json()
    assert resp.headers["x-dfo-freshness"] == body["freshness"]
    return body["freshness"], body["frame"]["content_version"], body["mode"]


def _drawn_on(card: dict) -> str:
    """The content version of the one frame a card read is drawn on."""
    (frame,) = card["resolved_payload"]["provenance"]["inputs"]
    return frame["content_version"]


@pytest.mark.parametrize(
    ("answer", "freshness", "frame"),
    [
        (None, "current", STORED),
        (MOVED, "current", MOVED),
        (NewestPending(retry_after_s=30), "pending", STORED),
        (RuntimeError("refresh refused"), "stale", STORED),
        (_UNREADABLE, "stale", STORED),
    ],
    ids=["unchanged", "newer", "pending", "check-failed", "newer-unreadable"],
)
def test_a_live_slots_card_is_drawn_on_the_frame_its_data_serves(
    door: Door,
    answer: FrameRef | NewestPending | Exception | None,
    freshness: str,
    frame: FrameRef,
):
    card = door.card()
    share = door.share(card, latest=True)
    door.newest.answer = answer

    resp = door.slot_card(share["id"])
    data = door.data(share["id"])

    assert resp.status_code == 200, resp.json()
    body = resp.json()
    assert (body["component_id"], body["revision"]) == (card, 1)
    assert body["freshness"] == resp.headers["x-dfo-freshness"] == freshness
    assert stated(data)[:2] == (freshness, frame.content_version)
    assert _drawn_on(body) == frame.content_version
    assert resp.headers["access-control-allow-origin"] == "*"
    assert resp.headers["cache-control"] == "no-cache"
    assert resp.headers["x-dfo-checked-at"] == _START.isoformat()
    assert door.newest.asked == [STORED]
    assert door.newest.renderings == [_rendering(STORED)]


def test_a_live_slot_answers_once_the_task_create_its_check_offered_has_run(door: Door):
    """A live slot's newest-data check offers the refill queue of a file whose move facts are
    unread to the task create pool, and the door joins it before it answers."""
    share = door.share(door.card(), latest=True)
    creates = SlowCreates()
    door.newest.during = creates.offer
    try:
        resp = door.slot_card(share["id"])

        assert resp.status_code == 200, resp.json()
        assert creates.ran.is_set()
    finally:
        creates.close()


def _frameless_card_etag(share_id: str, body: Mapping[str, Any], *, mode: str) -> str:
    """The ETag a slot card read carried while its body stated no `frame`: the hash of the
    share, mode, slot, card, frame, freshness, route and retention, with no body version."""
    frame = body["frame"]
    validator = {
        "share": share_id,
        "mode": mode,
        "slot": 1,
        "card": [body["component_id"], body["revision"]],
        "frame": [frame["spec_id"], frame["content_version"]],
        "freshness": body["freshness"],
        "variant": "card",
        "drawn_with": [body["retention"], None],
    }
    encoded = json.dumps(validator, sort_keys=True, separators=(",", ":")).encode()
    return f'"{hashlib.sha256(encoded).hexdigest()[:32]}"'


def test_a_snapshot_slots_card_is_the_cards_read_with_a_strong_etag(door: Door):
    card = door.card()
    share = door.share(card, latest=False)
    read = door.client.get(f"/api/presentation/components/{card}").json()

    resp = door.slot_card(share["id"], headers={"accept-encoding": "identity"})
    etag = resp.headers["etag"]
    again = door.slot_card(share["id"], headers={"if-none-match": etag})
    # A cache holding the body from before the card read stated its frame gets the new body.
    stale_etag = _frameless_card_etag(share["id"], resp.json(), mode="snapshot")
    frameless = door.slot_card(
        share["id"], headers={"if-none-match": stale_etag, "accept-encoding": "identity"}
    )

    assert resp.status_code == 200
    assert resp.json() == {**read, "frame": _wire(STORED), "freshness": "current"}
    assert resp.headers["cache-control"] == "no-cache"
    assert etag.startswith('"') and etag.endswith('"')
    assert (again.status_code, again.content) == (304, b"")
    assert (frameless.status_code, frameless.headers["etag"]) == (200, etag)
    assert frameless.json()["frame"] == _wire(STORED)
    served = door.client.get(f"/api/presentation/shares/{share['id']}/history").json()["served"]
    assert [entry["frame"]["content_version"] for entry in served] == [STORED.content_version]
    assert door.newest.asked == []


def test_a_snapshot_slot_serves_its_cards_frame_as_json_rows_any_origin_may_read(door: Door):
    share = door.share(door.card(), latest=False)

    resp = door.data(share["id"])

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/json"
    assert resp.headers["access-control-allow-origin"] == "*"
    assert "x-dfo-freshness" in resp.headers["access-control-expose-headers"]
    assert resp.headers["cache-control"] == "no-cache"
    assert "x-dfo-checked-at" not in resp.headers
    body = resp.json()
    assert stated(resp) == ("current", STORED.content_version, "snapshot")
    assert (body["share_id"], body["slot"], body["revision"]) == (share["id"], 1, 1)
    assert body["rows"] and {"series", "value", "time_period"} <= set(body["rows"][0])
    assert door.newest.asked == []


@pytest.mark.parametrize("origin", [_SITE, "https://news.example"], ids=["listed", "other"])
def test_with_cors_on_any_origin_reads_a_slots_headers_and_sends_if_none_match(
    cors_door: Door, origin: str
):
    share = cors_door.share(cors_door.card(), latest=True)
    url = f"/api/presentation/shares/{share['id']}/slots/1/data"

    preflight = cors_door.client.options(
        url,
        headers={
            "origin": origin,
            "access-control-request-method": "GET",
            "access-control-request-headers": "if-none-match",
        },
    )
    read = cors_door.client.get(url, headers={"origin": origin})
    again = cors_door.client.get(
        url, headers={"origin": origin, "if-none-match": read.headers["etag"]}
    )
    write = cors_door.client.options(
        f"/api/presentation/shares/{share['id']}",
        headers={"origin": "https://news.example", "access-control-request-method": "PUT"},
    )

    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "*"
    assert "if-none-match" in preflight.headers["access-control-allow-headers"].lower()
    assert read.headers["access-control-allow-origin"] in {origin, "*"}
    exposed = {
        name.strip().lower() for name in read.headers["access-control-expose-headers"].split(",")
    }
    assert {"etag", "x-dfo-freshness", "x-dfo-checked-at", "x-dfo-trace-id"} <= exposed
    assert again.status_code == 304
    assert "access-control-allow-origin" not in write.headers


def test_a_matching_if_none_match_answers_304_and_gzip_carries_the_etag_weak(door: Door):
    share = door.share(door.card(), latest=False)
    url = f"/api/presentation/shares/{share['id']}/slots/1/data"
    identity = door.client.get(url, headers={"accept-encoding": "identity"})
    etag = identity.headers["etag"]

    gzipped = door.client.get(url, headers={"accept-encoding": "gzip"})
    again = door.client.get(url, headers={"if-none-match": f'"other", {etag}'})
    weak = door.client.get(url, headers={"if-none-match": f"W/{etag}"})
    other = door.client.get(url, headers={"if-none-match": '"other"'})

    assert etag.startswith('"') and etag.endswith('"')
    assert gzipped.headers["etag"] == f"W/{etag}"
    assert (again.status_code, again.content) == (304, b"")
    assert again.headers["x-dfo-freshness"] == "current"
    assert (weak.status_code, weak.headers["etag"]) == (304, f"W/{etag}")
    assert other.status_code == 200


def test_csv_and_parquet_serve_the_same_rows_as_files(door: Door):
    share = door.share(door.card(), latest=False)
    rows = door.data(share["id"]).json()["rows"]

    csv = door.data(share["id"], format="csv")
    parquet = door.data(share["id"], format="parquet")

    assert csv.headers["content-type"].startswith("text/csv")
    assert csv.headers["x-dfo-freshness"] == "current"
    assert "attachment" in csv.headers["content-disposition"]
    assert len(csv.text.strip().splitlines()) == len(rows) + 1
    assert pq.read_table(io.BytesIO(parquet.content)).to_pylist() == rows
    assert len({csv.headers["etag"], parquet.headers["etag"]}) == 2


@pytest.mark.parametrize(
    ("latest", "served"),
    [(True, MOVED), (False, STORED)],
    ids=["live-moved", "snapshot"],
)
def test_bundles_and_xlsx_serve_the_rows_of_the_frame_the_slot_serves(
    door: Door, latest: bool, served: FrameRef
):
    share = door.share(door.card(), latest=latest)
    door.newest.answer = MOVED
    rows = door.data(share["id"])
    values = _values(rows.json())

    bundled = door.data(share["id"], format="csv", bundle="true")
    xlsx_bundle = door.data(share["id"], format="xlsx", bundle="true")
    xlsx = door.data(share["id"], format="xlsx")
    again = door.client.get(
        f"/api/presentation/shares/{share['id']}/slots/1/data",
        params={"bundle": "true", "format": "csv"},
        headers={"if-none-match": bundled.headers["etag"]},
    )

    archive = zipfile.ZipFile(io.BytesIO(bundled.content))
    (data_file,) = (
        name for name in archive.namelist() if name.startswith("data/") and name != "data/codes.csv"
    )
    bundled_rows = list(csv.DictReader(io.StringIO(archive.read(data_file).decode())))
    xlsx_archive = zipfile.ZipFile(io.BytesIO(xlsx_bundle.content))
    sheet = openpyxl.load_workbook(io.BytesIO(xlsx.content)).active
    assert sheet is not None
    header, *cells = sheet.iter_rows(values_only=True)
    for resp in (bundled, xlsx_bundle, xlsx):
        assert resp.status_code == 200
        assert resp.headers["x-dfo-freshness"] == "current"
        assert resp.headers["cache-control"] == "no-cache"
        assert resp.headers["access-control-allow-origin"] == "*"
        assert "attachment" in resp.headers["content-disposition"]
    assert bundled.headers["content-type"] == xlsx_bundle.headers["content-type"]
    assert bundled.headers["content-type"] == "application/zip"
    assert {"datapackage.json", "CITATION.cff", "README.md"} <= set(archive.namelist())
    assert [float(row["value"]) for row in bundled_rows] == values
    assert any(name.endswith(".xlsx") for name in xlsx_archive.namelist())
    assert [row[header.index("value")] for row in cells] == values
    assert len({bundled.headers["etag"], xlsx_bundle.headers["etag"], xlsx.headers["etag"]}) == 3
    assert again.status_code == 304
    assert stated(rows)[1] == served.content_version


def test_a_live_slot_checks_for_newer_data_at_most_once_per_fifteen_minutes(door: Door):
    share = door.share(door.card(), latest=True)

    first = door.data(share["id"])
    door.later(minutes=14, seconds=59)
    within = door.data(share["id"])
    door.later(seconds=1)
    after = door.data(share["id"])

    assert door.newest.asked == [STORED, STORED]
    assert stated(first) == ("current", STORED.content_version, "live")
    assert first.headers["cache-control"] == "no-cache"
    assert first.headers["x-dfo-checked-at"] == _START.isoformat()
    assert within.headers["x-dfo-checked-at"] == _START.isoformat()
    assert after.headers["x-dfo-checked-at"] == (_START + timedelta(minutes=15)).isoformat()
    assert first.headers["etag"] == within.headers["etag"] == after.headers["etag"]


def test_a_read_during_a_check_states_the_last_check_and_runs_none_of_its_own(door: Door):
    share = door.share(door.card(), latest=True)
    during = []
    door.newest.during = lambda: during.append(door.data(share["id"]))
    first = door.data(share["id"])
    door.later(minutes=15)
    door.newest.answer = MOVED
    door.newest.during = lambda: during.append(door.data(share["id"]))
    due = door.data(share["id"])

    (in_first, in_due) = during
    assert door.newest.asked == [STORED, STORED]
    assert stated(in_first)[:2] == ("pending", STORED.content_version)
    assert "x-dfo-checked-at" not in in_first.headers
    assert stated(first)[0] == "current"
    assert stated(in_due)[:2] == ("current", STORED.content_version)
    assert in_due.headers["x-dfo-checked-at"] == _START.isoformat()
    assert stated(due)[:2] == ("current", MOVED.content_version)
    assert due.headers["x-dfo-checked-at"] == (_START + timedelta(minutes=15)).isoformat()


def test_a_read_time_check_leaves_a_check_the_slot_pass_wrote_while_it_ran(
    door: Door, caplog: pytest.LogCaptureFixture
):
    share = door.share(door.card(), latest=True)
    deps = getattr(door.client.app.state, SHARES_DEPS_SLOT.name)
    card = deps.share_store.read_share(share_id=share["id"]).slots[0].card
    passed = FrameRef(spec_id=STORED.spec_id, content_version="cv_" + "c" * 32)
    switched = []

    def pass_switches() -> None:
        # The slot pass moves the slot from the frame the read's check started from.
        switched.append(
            deps.share_store.set_slot_check(
                share_id=share["id"],
                slot=1,
                card=card,
                read=STORED,
                check=SlotCheck(
                    frame=passed,
                    freshness="current",
                    checked_at=door.clock(),
                    next_check_at=door.clock() + timedelta(days=1),
                ),
            )
        )

    door.newest.answer = MOVED
    door.newest.during = pass_switches
    with caplog.at_level(logging.INFO, logger=share_slots.__name__):
        read = door.data(share["id"])

    declined = [
        fields
        for r in caplog.records
        if "slot_check" in (fields := getattr(r, JSON_FIELDS_ATTR, {}))
    ]
    assert declined == [
        {"share_digest": key_digest("share", share["id"]), "slot": 1, "slot_check": "declined"}
    ]
    assert switched == [True]
    assert stated(read)[:2] == ("current", MOVED.content_version)
    check = deps.share_store.slot_check(share_id=share["id"], slot=1, card=card)
    assert check is not None
    assert (check.frame, check.freshness) == (passed, "current")


def test_a_claim_whose_read_never_records_its_check_expires_within_two_minutes(door: Door):
    share = door.share(door.card(), latest=True)
    door.data(share["id"])
    door.later(minutes=15)
    deps = getattr(door.client.app.state, SHARES_DEPS_SLOT.name)
    card = deps.share_store.read_share(share_id=share["id"]).slots[0].card
    claims = []
    door.newest.during = lambda: claims.append(
        deps.share_store.slot_check(share_id=share["id"], slot=1, card=card)
    )
    door.data(share["id"])
    # Put back the claim as a read that died before recording its check would have left it.
    (claim,) = claims
    deps.share_store.record_slot_check(
        share_id=share["id"], slot=1, card=card, check=claim, read=claim.frame
    )

    door.clock.at = claim.next_check_at - timedelta(seconds=1)
    held = door.data(share["id"])
    door.later(seconds=1)
    door.newest.answer = MOVED
    freed = door.data(share["id"])

    assert claim.next_check_at - (_START + timedelta(minutes=15)) <= timedelta(minutes=2)
    assert len(door.newest.asked) == 3
    assert held.headers["x-dfo-checked-at"] == _START.isoformat()
    assert stated(freed)[:2] == ("current", MOVED.content_version)


@pytest.mark.parametrize(
    ("retry_after_s", "due_in_s"),
    [(30.0, 30), (0.0, 1), (-5.0, 1), (7200.0, 900)],
    ids=["retry-time", "floor-one-second", "negative-floor", "ceiling-the-window"],
)
def test_a_pending_slot_is_checked_again_after_its_retry_time_and_not_before(
    door: Door, retry_after_s: float, due_in_s: int
):
    share = door.share(door.card(), latest=True)
    door.newest.answer = NewestPending(retry_after_s=retry_after_s)
    pending = door.data(share["id"])
    door.newest.answer = MOVED

    door.later(seconds=due_in_s - 1)
    early = door.data(share["id"])
    door.later(seconds=1)
    due = door.data(share["id"])

    assert stated(pending)[0] == stated(early)[0] == "pending"
    assert stated(due)[:2] == ("current", MOVED.content_version)
    assert door.newest.asked == [STORED, STORED]


def test_a_current_slot_waits_the_full_window_even_after_a_pending_check_was_short(door: Door):
    share = door.share(door.card(), latest=True)
    door.newest.answer = NewestPending(retry_after_s=30)
    door.data(share["id"])
    door.newest.answer = MOVED
    door.later(seconds=30)
    door.data(share["id"])

    door.later(minutes=14, seconds=59)
    within = door.data(share["id"])
    door.later(seconds=1)
    door.data(share["id"])

    assert stated(within)[0] == "current"
    assert len(door.newest.asked) == 3


def test_a_live_slot_follows_newer_data_and_states_pending_and_stale_on_its_last_frame(
    door: Door,
):
    share = door.share(door.card(), latest=True)
    stored_values = _values(door.data(share["id"]).json())
    states = []
    for answer in (
        MOVED,
        NewestPending(retry_after_s=30),
        RuntimeError("refresh refused"),
        MOVED,
    ):
        door.later(minutes=15)
        door.newest.answer = answer
        resp = door.data(share["id"])
        states.append((*stated(resp)[:2], _values(resp.json()) == stored_values))

    assert states == [
        ("current", MOVED.content_version, False),
        ("pending", MOVED.content_version, False),
        ("stale", MOVED.content_version, False),
        ("current", MOVED.content_version, False),
    ]
    assert door.newest.asked == [STORED] * 5


def test_a_live_slot_whose_card_cannot_draw_the_newer_frame_serves_its_own_as_stale(
    door: Door,
):
    share = door.share(door.card(), latest=True)
    door.newest.answer = _UNREADABLE

    first = door.data(share["id"])
    door.later(minutes=1)
    second = door.data(share["id"])

    assert stated(first) == stated(second) == ("stale", STORED.content_version, "live")
    assert door.newest.asked == [STORED]


def _deflated_apart() -> AnalysisRefused:
    def usd(basis: str) -> UnitRequest:
        return UnitRequest(
            currency="USD", prices="constant", base_year=2024, recipe=None, deflation_basis=basis
        )

    return AnalysisRefused(
        Refusal.cross_frame_unit_mismatch(
            left_label="aid",
            left_unit=usd("donor"),
            right_label="debt",
            right_unit=usd("recipient"),
        )
    )


@pytest.mark.parametrize(
    ("newest", "drawn", "line", "fields"),
    [
        pytest.param(
            _deflated_apart(),
            None,
            "newer-data check",
            {"code": "cross_frame_unit_mismatch"},
            id="derived-frame-refused",
        ),
        pytest.param(
            StoredRecipeInvalid(
                spec_id="ops_" + "0" * 32,
                content_version="ocv_" + "0" * 32,
                at="tree.op_spec.parameters.rolling.window_end",
            ),
            None,
            "newer-data check",
            {"code": "internal_error"},
            id="derived-recipe-corrupt",
        ),
        pytest.param(
            _UNREADABLE,
            ConstraintViolation(
                constraint_id="comparable_units_required",
                pointer="/select",
                detail="exemplar",
                fix="exemplar fix",
            ),
            "cannot draw",
            {"code": "constraint_violation", "constraint_id": "comparable_units_required"},
            id="card-refused-on-the-newer-frame",
        ),
    ],
)
@pytest.mark.parametrize("classifies", [True, False], ids=["classified", "classifier-raises"])
def test_a_live_slot_logs_the_code_of_the_refusal_that_left_it_stale(
    door: Door,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    newest: object,
    drawn: Exception | None,
    line: str,
    fields: dict[str, str],
    classifies: bool,
):
    """A refusal on refresh is found by its code in the slot's warning, a derived frame's by
    the analysis refusal's own code and a card's by its constraint id. A classifier that
    raises leaves the warning without the fields, and the slot still serves stale."""
    if not classifies:

        def raises(exc: Exception) -> None:
            raise LookupError("no status registered")

        monkeypatch.setattr(drawing_refusal, "classify_components_exception", raises)
        monkeypatch.setattr(share_slots, "classify_datasets_exception", raises)
        fields = {}
    share = door.share(door.card(), latest=True)
    door.newest.answer = cast("FrameRef | Exception", newest)
    if drawn is not None:
        door.frame_store.refusals[_UNREADABLE] = drawn

    with caplog.at_level(logging.WARNING, logger="dfo_apis.presentation.shares.slots"):
        resp = door.data(share["id"])

    assert stated(resp)[0] == "stale"
    (record,) = [one for one in caplog.records if line in one.getMessage()]
    assert getattr(record, JSON_FIELDS_ATTR) == fields


@pytest.mark.parametrize("code", ["recipe_not_migrated", "recipe_frozen"])
def test_a_live_slot_whose_recipe_no_run_replays_stays_stale_without_a_traceback(
    door: Door, caplog: pytest.LogCaptureFixture, code: str
):
    """A derived card whose recipe no run replays keeps its last frame `stale`, logged with the
    refusal's code and no traceback, and is checked again only after `FRESHNESS_WINDOW`."""
    share = door.share(door.card(), latest=True)
    door.newest.answer = NewestUnreplayable(code=code)

    with caplog.at_level(logging.INFO, logger="dfo_apis.presentation.shares.slots"):
        first = door.data(share["id"])
    door.later(minutes=14)
    inside = door.data(share["id"])

    assert stated(first) == stated(inside) == ("stale", STORED.content_version, "live")
    assert door.newest.asked == [STORED]
    records = [one for one in caplog.records if one.name == "dfo_apis.presentation.shares.slots"]
    assert [(one.levelno, one.exc_info) for one in records] == [(logging.INFO, None)]
    assert getattr(records[0], JSON_FIELDS_ATTR) == {"code": code}


def test_a_slot_whose_stored_intent_no_longer_draws_tells_its_reader_not_to_retry(door: Door):
    """The share's reader cannot change the card's stored intent, so a refusal of it states
    `do_not_retry` where the card's own write would state `correct_and_retry`."""
    share = door.share(door.card(), latest=False)
    door.frame_store.refusals[STORED] = ConstraintViolation(
        constraint_id="comparable_units_required",
        pointer="/select",
        detail="exemplar",
        fix="exemplar fix",
    )

    body = door.data(share["id"]).json()

    assert (body["code"], body["retry_mode"], body["retryable"]) == (
        "constraint_violation",
        "do_not_retry",
        False,
    )


@pytest.mark.parametrize(
    ("raised", "wait_s"),
    [
        pytest.param(
            FrameUnavailable(reason="io", detail="exemplar", retry_after_s=7.0), 7, id="io"
        ),
        pytest.param(FrameUnavailable(reason="busy", detail="exemplar"), 30, id="busy"),
        pytest.param(PresentationStoreUnavailable("exemplar"), 30, id="store-unavailable"),
        pytest.param(
            ReleaseMismatch(catalog_version="2020.1.0", detail="exemplar"),
            30,
            id="release-mismatch",
        ),
        pytest.param(
            NewestNotReady("exemplar", retry_after_s=1), 30, id="retry-after-under-the-floor"
        ),
        pytest.param(NewestNotReady("exemplar", retry_after_s=120), 120, id="retry-after"),
        pytest.param(FrameUnavailable(reason="expired", detail="exemplar"), None, id="expired"),
        pytest.param(
            PresentationStoreUnavailable("exemplar", sqlstate="42601"),
            None,
            id="store-permanent",
        ),
    ],
)
def test_a_live_slot_serves_its_own_frame_until_a_transient_failure_s_wait_ends(
    door: Door, monkeypatch: pytest.MonkeyPatch, raised: Exception, wait_s: int | None
):
    """A transient failure stores the slot `stale` on the card's own frame until its wait, and
    the reads inside it do not draw the failing frame. A permanent one stores it until the next
    check, past both reads here. Every read records the frame it served."""
    served: list[FrameRef] = []
    record_served = LiveShareStore.record_served

    def counting(self: LiveShareStore, **kwargs: Any) -> object:
        served.append(kwargs["frame"])
        return record_served(self, **kwargs)

    monkeypatch.setattr(LiveShareStore, "record_served", counting)
    share = door.share(door.card(), latest=True)
    door.newest.answer = MOVED
    door.frame_store.refusals[MOVED] = raised
    served.clear()

    first = door.data(share["id"])
    door.later(seconds=(wait_s or 60) - 1)
    inside = door.data(share["id"])
    moved_loads = door.frame_store.loads.count(MOVED)
    del door.frame_store.refusals[MOVED]
    door.later(seconds=2)
    after = door.data(share["id"])

    stale = ("stale", STORED.content_version, "live")
    assert stated(first) == stated(inside) == stale
    assert moved_loads == 1
    if wait_s is None:
        assert stated(after) == stale
        assert door.newest.asked == [STORED]
        assert served == [STORED] * 3
    else:
        assert stated(after) == ("current", MOVED.content_version, "live")
        assert door.newest.asked == [STORED] * 2
        assert served == [STORED, STORED, MOVED]


@pytest.mark.parametrize("last_drawable", [True, False])
def test_a_transient_failure_keeps_a_live_slot_on_its_last_good_frame(
    door: Door, last_drawable: bool
):
    """A slot current on a newer frame serves that frame `stale` through a transient failure of
    a newer one still, and keeps it through the pending check that follows. When that frame
    cannot be drawn either, the slot serves the card's own frame in its place."""
    newer = FrameRef(spec_id=STORED.spec_id, content_version="cv_" + "c" * 32)
    door.frame_store.refusals[newer] = FrameUnavailable(
        reason="io", detail="exemplar", retry_after_s=7.0
    )
    share = door.share(door.card(), latest=True)
    door.newest.answer = MOVED
    first = door.data(share["id"])
    door.later(minutes=16)
    door.newest.answer = newer
    if not last_drawable:
        door.frame_store.refusals[MOVED] = FrameUnavailable(reason="expired", detail="exemplar")
    failed = door.data(share["id"])
    door.later(seconds=6)
    inside = door.data(share["id"])
    door.later(seconds=2)
    door.newest.answer = NewestPending(retry_after_s=30)
    pending = door.data(share["id"])

    held = MOVED if last_drawable else STORED
    assert stated(first) == ("current", MOVED.content_version, "live")
    assert stated(failed) == stated(inside) == ("stale", held.content_version, "live")
    assert stated(pending) == ("pending", held.content_version, "live")
    assert door.frame_store.loads.count(newer) == 1


def test_a_live_slot_with_no_datasets_surface_serves_its_cards_frame_as_stale(
    release_registry: FakeReleaseRegistry,
):
    frame_store = FakeFrameStore()
    frame_store.put(resolved_frame=_frame(STORED))
    presentation = FakePresentationStore()
    surface = presentation_surface(
        frame_store=frame_store,
        revision_store=FakeRevisionStore(),
        release_registry=release_registry,
        share_store=LiveShareStore(store=presentation),
        check_frame=none_withdrawn,
        allowances=Allowances(limit=50),
        caller_settings=CallerSettings(caller_hmac_key=SecretStr("share-data-test-key")),
    )
    with TestClient(
        create_app([surface]), raise_server_exceptions=False, headers=_HEADERS
    ) as client:
        door = Door(client, frame_store=frame_store, newest=_Newest(), presentation=presentation)
        share = door.share(door.card(), latest=True)

        resp = door.data(share["id"])

    assert stated(resp) == ("stale", STORED.content_version, "live")


def test_a_replacement_puts_a_new_card_in_the_slot_with_no_check(door: Door):
    share = door.share(door.card(), latest=True)
    door.data(share["id"])
    replaced = door.client.put(
        f"/api/presentation/shares/{share['id']}",
        json={"cards": [{"component_id": door.card(), "revision": 1}]},
        headers={_TOKEN: share["write_token"]},
    )
    assert replaced.status_code == 200, replaced.json()

    door.data(share["id"])

    assert door.newest.asked == [STORED, STORED]


_FRAME_QUERY = f"spec_id={STORED.spec_id}&content_version={STORED.content_version}"


@pytest.mark.parametrize(
    ("path", "status", "code"),
    [
        ("slots/2/data", 404, "not_found"),
        ("slots/0/data", 400, "request_invalid"),
        ("slots/1/data?format=zip", 400, "request_invalid"),
        ("slots/1/data?bundle=true", 400, "request_invalid"),
        (f"slots/1/data?spec_id={STORED.spec_id}", 400, "request_invalid"),
        (f"slots/1?content_version={STORED.content_version}", 400, "request_invalid"),
        (
            f"slots/1?spec_id=spec-x&content_version={STORED.content_version}",
            400,
            "request_invalid",
        ),
        (f"slots/1/data?{_FRAME_QUERY}&component_id=c-x", 400, "request_invalid"),
        (f"slots/1?{_FRAME_QUERY}&revision=1", 400, "request_invalid"),
        ("slots/1/data?component_id=c-x&revision=1", 400, "request_invalid"),
        (f"slots/1?{_FRAME_QUERY}&component_id=c-x&revision=0", 400, "request_invalid"),
        (
            f"slots/1/data?{_FRAME_QUERY}&component_id=not%20an%20id&revision=1",
            400,
            "request_invalid",
        ),
    ],
    ids=[
        "no-such-slot",
        "slot-zero",
        "unknown-format",
        "json-bundle",
        "spec-id-alone",
        "content-version-alone",
        "malformed-spec-id",
        "component-id-without-revision",
        "revision-without-component-id",
        "card-without-frame",
        "revision-zero",
        "malformed-component-id",
    ],
)
def test_a_slot_the_share_does_not_have_refuses(door: Door, path: str, status: int, code: str):
    share = door.share(door.card(), latest=True)

    resp = door.client.get(f"/api/presentation/shares/{share['id']}/{path}")

    assert (resp.status_code, resp.json()["code"]) == (status, code)


@pytest.mark.parametrize(
    ("reason", "status", "code", "retryable"),
    [
        ("expired", 404, "frame_unavailable", True),
        ("revoked", 404, "frame_unavailable", False),
        ("ops_unsupported", 404, "frame_unavailable", True),
        ("missing_rendering", 404, "frame_unavailable", False),
        ("digest_mismatch", 404, "frame_unavailable", False),
        ("quarantined", 404, "frame_unavailable", False),
        ("recipe_pending", 404, "frame_unavailable", True),
        ("unknown", 404, "frame_unavailable", False),
        ("io", 503, "service_unavailable", True),
        ("recipe_unreadable", 500, "internal_error", False),
    ],
)
def test_a_slot_whose_frame_does_not_load_answers_by_cause(
    door: Door,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
    status: int,
    code: str,
    retryable: bool,
):
    share = door.share(door.card(), latest=False)

    def unloadable(*, frame_ref: FrameRef) -> ResolvedFrame:
        raise FrameUnavailable(reason=reason, detail="exemplar")

    monkeypatch.setattr(door.frame_store, "load", unloadable)
    resp = door.data(share["id"])

    body = resp.json()
    assert (resp.status_code, body["code"], body["retryable"]) == (status, code, retryable)
    assert body["cause"]["code"] == reason


def test_an_emptied_slot_and_a_notes_slot_answer_not_found(door: Door):
    note = door.card({"type": "note_narration", "text": "Grants rose."})
    share = door.share(door.card(), note, latest=True, kind="canvas")
    door.client.put(
        f"/api/presentation/shares/{share['id']}",
        json={"cards": [{"component_id": note, "revision": 1}]},
        headers={_TOKEN: share["write_token"]},
    )

    note_slot, emptied = door.data(share["id"], 1), door.data(share["id"], 2)
    note_card, emptied_card = door.slot_card(share["id"], 1), door.slot_card(share["id"], 2)

    assert (note_slot.status_code, note_slot.json()["code"]) == (404, "not_found")
    assert (emptied.status_code, emptied.json()["code"]) == (404, "not_found")
    # A note draws no frame, so its card is its stored read.
    assert note_card.status_code == 200, note_card.json()
    assert (note_card.json()["freshness"], note_card.json()["retention"]) == ("current", None)
    assert (emptied_card.status_code, emptied_card.json()["code"]) == (404, "not_found")


@pytest.mark.parametrize("taken_down", [True, False], ids=["taken-down", "no-record"])
def test_a_slot_card_refuses_a_frame_taken_down_even_to_a_client_that_cached_it(
    door: Door, monkeypatch: pytest.MonkeyPatch, taken_down: bool
):
    def unreadable(frame_ref: FrameRef, *, snapshot_reader) -> dict[str, object]:
        raise RetentionUnreadable(
            subject_id=frame_ref.spec_id,
            content_version=frame_ref.content_version,
            reason="",
            taken_down=gone,
        )

    monkeypatch.setattr(presentation_retention, "frame_retention", unreadable)
    share = door.share(door.card(), latest=False)
    gone = False
    cached = door.slot_card(share["id"])
    assert (cached.status_code, cached.json()["retention"]) == (200, None)

    gone = taken_down
    read = door.slot_card(share["id"])
    again = door.slot_card(share["id"], headers={"if-none-match": cached.headers["etag"]})

    assert (read.status_code, again.status_code) == ((404, 404) if taken_down else (200, 304))
    if taken_down:
        assert read.json()["code"] == again.json()["code"] == "frame_unavailable"
        assert read.json()["cause"]["code"] == "revoked"


@pytest.mark.parametrize(
    ("causes", "status"), [((), 200), (("takedown:cv_removed",), 503)], ids=["shown", "withdrawn"]
)
def test_a_slot_card_whose_frame_cannot_be_checked_is_refused_only_after_a_takedown_of_its_card(
    door: Door, monkeypatch: pytest.MonkeyPatch, causes: tuple[str, ...], status: int
):
    share = door.share(door.card(), latest=False)
    _hold(monkeypatch, {STORED: DatasetsStoreUnavailable("exemplar")})
    monkeypatch.setattr(LiveShareStore, "slot_withdrawals", lambda *_, **__: causes)

    resp = door.slot_card(share["id"])

    assert resp.status_code == status
    if status == 503:
        assert (resp.json()["code"], resp.json()["retryable"]) == ("service_unavailable", True)


def test_the_history_lists_each_frame_served_newest_first_with_its_retention(
    door: Door, monkeypatch: pytest.MonkeyPatch
):
    held = (_START - timedelta(days=1)).isoformat()
    retention = {STORED: {"pinned": True}, MOVED: {"pinned": False, "held_until": held}}

    def stated(frame_ref: FrameRef, *, snapshot_reader) -> dict[str, object]:
        if frame_ref not in retention:
            raise RetentionUnreadable(
                subject_id=frame_ref.spec_id, content_version=frame_ref.content_version, reason=""
            )
        return retention[frame_ref]

    monkeypatch.setattr(presentation_retention, "frame_retention", stated)
    card = door.card()
    share = door.share(card, latest=True)
    door.data(share["id"])
    door.data(share["id"], format="csv")
    door.later(minutes=15)
    door.newest.answer = MOVED
    door.data(share["id"])

    resp = door.client.get(f"/api/presentation/shares/{share['id']}/history")
    del retention[STORED]
    unreadable = door.client.get(f"/api/presentation/shares/{share['id']}/history").json()

    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == "*"
    served = resp.json()["served"]
    assert [
        (entry["slot"], entry["component_id"], entry["frame"]["content_version"])
        for entry in served
    ] == [(1, card, MOVED.content_version), (1, card, STORED.content_version)]
    assert [(entry["retention"], entry["fetchable"]) for entry in served] == [
        ({"pinned": False, "held_until": held}, False),
        ({"pinned": True}, True),
    ]
    assert served[0]["first_served_at"] >= served[1]["first_served_at"]
    assert (unreadable["served"][1]["retention"], unreadable["served"][1]["fetchable"]) == (
        None,
        False,
    )


def _seed_timeline(door: Door, share_id: str, times: list[datetime]) -> None:
    """Replace the share's timeline with one emptied-slot entry per time, `id` in list order."""
    rows = door.presentation.state.served_frames
    rows[:] = [row for row in rows if row["share_id"] != share_id]
    for at in times:
        rows.append(
            {
                "id": len(rows) + 1,
                "share_id": share_id,
                "slot": 1 + len(rows) % 3,
                "component_id": None,
                "component_revision": None,
                "frame_spec_id": None,
                "frame_content_version": None,
                "rendering": None,
                "first_served_at": at,
            }
        )


def _pages(door: Door, path: str, limit: int) -> list[dict]:
    pages = [door.client.get(path, params={"limit": limit}).json()]
    while pages[-1]["next"] is not None:
        params = {"limit": limit, "before": pages[-1]["next"]}
        pages.append(door.client.get(path, params=params).json())
    return pages


@pytest.mark.parametrize(
    "offsets_us",
    [[0, 1_000, 2_000, 3_000, 4_000], [0, 0, 1, 1, 999]],
    ids=["apart", "one-millisecond"],
)
def test_the_history_pages_every_entry_once_in_the_order_it_lists_them(
    door: Door, offsets_us: list[int]
):
    share = door.share(door.card(), latest=True)
    path = f"/api/presentation/shares/{share['id']}/history"
    _seed_timeline(door, share["id"], [_START + timedelta(microseconds=us) for us in offsets_us])

    whole = door.client.get(path).json()
    pages = _pages(door, path, limit=2)

    assert whole["next"] is None
    assert [entry["first_served_at"] for entry in whole["served"]] == sorted(
        (entry["first_served_at"] for entry in whole["served"]), reverse=True
    )
    assert [len(page["served"]) for page in pages] == [2, 2, 1]
    assert [entry for page in pages for entry in page["served"]] == whole["served"]


def test_the_history_holds_a_hundred_entries_unless_asked_for_more(door: Door):
    share = door.share(door.card(), latest=True)
    path = f"/api/presentation/shares/{share['id']}/history"
    _seed_timeline(door, share["id"], [_START + timedelta(seconds=n) for n in range(101)])

    default = door.client.get(path).json()
    most = door.client.get(path, params={"limit": 500}).json()
    rest = door.client.get(path, params={"before": default["next"]}).json()

    assert (len(default["served"]), len(most["served"]), most["next"]) == (100, 101, None)
    assert default["served"] == most["served"][:100]
    assert (rest["served"], rest["next"]) == (most["served"][100:], None)


@pytest.mark.parametrize(
    "params",
    [
        {"limit": "0"},
        {"limit": "501"},
        {"limit": "ten"},
        {"before": ""},
        {"before": "not a cursor"},
        {"before": "MTc2MTY0MjAwMDAwMDAwMC4w"},
        {"before": "MTc2MTY0MjAwMDAwMDAwMC4xMg=="},
        {"before": "OTk5OTk5OTk5OTk5OTk5OTk5OTk5OS4x"},
    ],
    ids=["zero", "over-max", "not-a-number", "empty", "not-base64", "id-zero", "padded", "far"],
)
def test_a_history_limit_out_of_range_or_a_cursor_no_page_gave_refuses_request_invalid(
    door: Door, params: dict[str, str]
):
    share = door.share(door.card(), latest=True)

    resp = door.client.get(f"/api/presentation/shares/{share['id']}/history", params=params)

    assert (resp.status_code, resp.json()["code"]) == (400, "request_invalid")
    assert resp.headers["access-control-allow-origin"] == "*"


def test_the_history_reads_each_frames_retention_once(door: Door, monkeypatch: pytest.MonkeyPatch):
    read: list[FrameRef] = []

    def stated(frame_ref: FrameRef, *, snapshot_reader) -> dict[str, object]:
        read.append(frame_ref)
        return {"pinned": True}

    monkeypatch.setattr(presentation_retention, "frame_retention", stated)
    share = door.share(door.card(), door.card(), door.card(), latest=True, kind="canvas")
    read.clear()

    served = door.client.get(f"/api/presentation/shares/{share['id']}/history").json()["served"]

    assert [(entry["frame"]["content_version"], entry["fetchable"]) for entry in served] == [
        (STORED.content_version, True)
    ] * 3
    assert read == [STORED]


def test_a_create_and_a_replace_record_what_the_slots_show_before_any_read(door: Door):
    first, second = door.card(), door.card()
    share = door.share(first, latest=True)
    history_path = f"/api/presentation/shares/{share['id']}/history"

    def shown() -> set[tuple[int, str, str]]:
        served = door.client.get(history_path).json()["served"]
        return {
            (entry["slot"], entry["component_id"], entry["frame"]["content_version"])
            for entry in served
        }

    created = shown()
    door.client.put(
        f"/api/presentation/shares/{share['id']}",
        json={"cards": [{"component_id": second, "revision": 1}]},
        headers={_TOKEN: share["write_token"]},
    )

    assert created == {(1, first, STORED.content_version)}
    assert shown() == {(1, first, STORED.content_version), (1, second, STORED.content_version)}
    assert door.newest.asked == []


def test_the_history_records_a_slot_a_replace_empties_and_refills(door: Door):
    cards = [door.card(), door.card(), door.card()]
    share = door.share(*cards, latest=True, kind="canvas")
    share_path = f"/api/presentation/shares/{share['id']}"

    def replace(*shown: str) -> None:
        resp = door.client.put(
            share_path,
            json={"cards": [{"component_id": card, "revision": 1} for card in shown]},
            headers={_TOKEN: share["write_token"]},
        )
        assert resp.status_code == 200, resp.text

    def timeline(slot: int) -> list[str | None]:
        served = door.client.get(f"{share_path}/history").json()["served"]
        return [entry["component_id"] for entry in reversed(served) if entry["slot"] == slot]

    replace(cards[0])
    replace(cards[0])
    emptied = door.client.get(f"{share_path}/history").json()["served"]
    replace(*cards)

    assert [timeline(slot) for slot in (1, 2, 3)] == [
        [cards[0]],
        [cards[1], None, cards[1]],
        [cards[2], None, cards[2]],
    ]
    assert [entry for entry in emptied if entry["component_id"] is None] == [
        {
            "slot": slot,
            "component_id": None,
            "revision": None,
            "frame": None,
            "rendering": None,
            "first_served_at": entry["first_served_at"],
            "retention": None,
            "fetchable": False,
        }
        for slot, entry in ((3, emptied[0]), (2, emptied[1]))
    ]


def test_a_slot_whose_card_becomes_a_note_records_an_empty_entry(door: Door):
    card = door.card()
    note = door.card({"type": "note_narration", "text": "Grants rose."})
    share = door.share(card, latest=True)
    share_path = f"/api/presentation/shares/{share['id']}"

    resp = door.client.put(
        share_path,
        json={"cards": [{"component_id": note, "revision": 1}]},
        headers={_TOKEN: share["write_token"]},
    )

    assert resp.status_code == 200, resp.text
    served = door.client.get(f"{share_path}/history").json()["served"]
    assert [(entry["component_id"], entry["frame"]) for entry in served] == [
        (None, None),
        (card, {"spec_id": STORED.spec_id, "content_version": STORED.content_version}),
    ]


def test_a_write_whose_history_cannot_be_recorded_commits_nothing(door: Door):
    """A write records its history in its own transaction, so a failed record leaves no
    revision without its entries: the create stores no share and gives its unit back, the
    replace leaves the share at its revision, and a retry records both."""
    first, second = door.card(), door.card()
    deps = getattr(door.client.app.state, SHARES_DEPS_SLOT.name)
    body = {
        "cards": [{"component_id": first, "revision": 1}],
        "latest": True,
        "write_token": mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX),
    }

    def failing(fail: bool) -> None:
        door.presentation.fail_before = (
            (lambda sql, _: sql.startswith("INSERT INTO presentation.served_frame"))
            if fail
            else None
        )

    def create():
        return door.client.post("/api/presentation/shares", json=body, headers=_HEADERS)

    failing(True)
    refused_create = create()
    failing(False)
    share = create().json()
    share_path = f"/api/presentation/shares/{share['id']}"

    def replace():
        return door.client.put(
            share_path,
            json={"cards": [{"component_id": second, "revision": 1}]},
            headers={_TOKEN: share["write_token"]},
        )

    failing(True)
    refused_replace = replace()
    failing(False)
    unreplaced = door.client.get(share_path).json()["revision"]
    replaced = replace()

    assert (refused_create.status_code, refused_create.json()["code"]) == (
        503,
        "service_unavailable",
    )
    assert (refused_replace.status_code, refused_replace.json()["code"]) == (
        503,
        "service_unavailable",
    )
    assert list(door.presentation.state.shares) == [share["id"]]
    assert len(deps.allowances.spent) == 1
    assert (unreplaced, replaced.json()["revision"]) == (1, 2)
    assert [
        (entry["slot"], entry["component_id"])
        for entry in door.client.get(f"{share_path}/history").json()["served"]
    ] == [(1, second), (1, first)]


def test_a_replace_or_a_replayed_create_records_the_frame_a_kept_live_slot_serves(door: Door):
    """A live slot whose card keeps its place serves its last check's frame, so a write that
    keeps the card records that frame and never the card's own, which viewers no longer see."""
    kept, added = door.card(), door.card()
    body = {
        "cards": [{"component_id": kept, "revision": 1}],
        "latest": True,
        "kind": "canvas",
        "write_token": mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX),
    }
    share = door.client.post("/api/presentation/shares", json=body, headers=_HEADERS).json()
    share_path = f"/api/presentation/shares/{share['id']}"
    door.newest.answer = MOVED
    assert stated(door.data(share["id"]))[:2] == ("current", MOVED.content_version)

    replaced = door.client.put(
        share_path,
        json={
            "cards": [{"component_id": kept, "revision": 1}, {"component_id": added, "revision": 1}]
        },
        headers={_TOKEN: share["write_token"]},
    )
    replayed = door.client.post("/api/presentation/shares", json=body, headers=_HEADERS)

    assert (replaced.status_code, replayed.status_code) == (200, 201)
    served = door.client.get(f"{share_path}/history").json()["served"]
    assert [
        entry["frame"]["content_version"] for entry in reversed(served) if entry["slot"] == 1
    ] == [STORED.content_version, MOVED.content_version]


def test_a_snapshot_conversion_keeps_and_pins_the_frame_each_slot_serves(door: Door):
    card, other = door.card(), door.card()
    share = door.share(card, other, latest=True, kind="canvas")
    door.newest.answer = MOVED
    door.data(share["id"], 1)
    door.frame_store._pins.clear()
    snapshot_path = f"/api/presentation/shares/{share['id']}/snapshot"

    missing = door.client.post(snapshot_path)
    resp = door.client.post(snapshot_path, headers={_TOKEN: share["write_token"]})
    again = door.client.post(snapshot_path, headers={_TOKEN: share["write_token"]})

    assert (missing.status_code, missing.json()["code"]) == (403, "write_token_required")
    assert resp.status_code == 200, resp.json()
    body = resp.json()
    assert (body["latest"], body["revision"], body["data_urls"]) == (
        False,
        2,
        share["data_urls"],
    )
    assert again.json() == body
    assert sorted(door.frame_store.pins, key=str) == sorted(
        [(MOVED, card), (STORED, other)], key=str
    )
    read = door.client.get(f"/api/presentation/shares/{share['id']}").json()
    assert read["mode"] == "snapshot"
    assert [slot["card"]["frame"]["content_version"] for slot in read["slots"]] == [
        MOVED.content_version,
        STORED.content_version,
    ]
    door.later(hours=1)
    door.newest.asked.clear()
    first = door.data(share["id"], 1)
    assert stated(first) == ("current", MOVED.content_version, "snapshot")
    assert _drawn_on(door.slot_card(share["id"], 1).json()) == MOVED.content_version
    assert door.newest.asked == []
    replaced = door.client.put(
        f"/api/presentation/shares/{share['id']}",
        json={"cards": [{"component_id": card, "revision": 1}]},
        headers={_TOKEN: share["write_token"]},
    )
    assert (replaced.status_code, replaced.json()["code"]) == (409, "share_not_replaceable")


def _hold(
    monkeypatch: pytest.MonkeyPatch, retention: dict[FrameRef, dict[str, object] | Exception | None]
) -> list[FrameRef]:
    """State each frame's retention as `retention` gives it, raising an exception it gives.
    Returns the frames whose retention was read, in order."""
    read: list[FrameRef] = []

    def stated(frame_ref: FrameRef, *, snapshot_reader) -> dict[str, object] | None:
        read.append(frame_ref)
        answer = retention[frame_ref]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(presentation_retention, "frame_retention", stated)
    return read


def _named(door: Door, route: str, share_id: str, frame: FrameRef, **headers: str):
    path = f"/api/presentation/shares/{share_id}/slots/1{'/data' if route == 'data' else ''}"
    return door.client.get(path, params=_wire(frame), headers=headers)


@pytest.mark.parametrize("route", ["data", "card"])
@pytest.mark.parametrize(
    ("frame", "freshness"),
    [(STORED, "stale"), (MOVED, "current")],
    ids=["served-before-the-newest", "newest-served"],
)
def test_a_read_naming_a_frame_the_slot_served_serves_it_with_no_check(
    door: Door, monkeypatch: pytest.MonkeyPatch, route: str, frame: FrameRef, freshness: str
):
    read = _hold(monkeypatch, {STORED: {"pinned": True}, MOVED: {"pinned": True}})
    share = door.share(door.card(), latest=True)
    door.newest.answer = MOVED
    moved = door.data(share["id"]) if route == "data" else door.slot_card(share["id"])
    history = door.client.get(f"/api/presentation/shares/{share['id']}/history").json()
    read.clear()

    named = _named(door, route, share["id"], frame, **{"if-none-match": '"other"'})
    reads = list(read)
    again = _named(door, route, share["id"], frame, **{"if-none-match": named.headers["etag"]})

    assert named.status_code == 200, named.json()
    body = named.json()
    assert (body["frame"], body["freshness"]) == (_wire(frame), freshness)
    assert moved.json()["frame"] == _wire(MOVED)
    moved_by = _MOVED_BY if frame == MOVED else 0.0
    if route == "data":
        assert _values(body) == [row["value"] + moved_by for row in malaria_ethiopia_rows()]
    else:
        assert _drawn_on(body) == frame.content_version
        assert body["retention"] == {"pinned": True}
    # One retention read serves the checks, the body and the ETag.
    assert reads == [frame]
    assert named.headers["cache-control"] == "no-cache"
    assert named.headers["x-dfo-freshness"] == freshness
    assert "x-dfo-checked-at" not in named.headers
    assert (again.status_code, again.headers["etag"]) == (304, named.headers["etag"])
    assert again.headers["cache-control"] == "no-cache"
    # The named reads ran no check and recorded nothing, so the slot still serves its check.
    assert door.newest.asked == [STORED]
    assert door.client.get(f"/api/presentation/shares/{share['id']}/history").json() == history
    assert door.data(share["id"]).json()["frame"] == _wire(MOVED)


def _revised(door: Door) -> tuple[str, int]:
    """A card revised once: its component id and the revision the revise made."""
    created = door.client.post(
        "/api/presentation/components",
        json={
            "intent": {
                "type": "line_chart",
                "frame_ref": _wire(STORED),
                "select": {
                    "stat_var": "dcid:MalariaGrantDisbursements",
                    "recipient": "country/ETH",
                },
                "title": "Malaria grants to Ethiopia",
            }
        },
        headers=_HEADERS,
    ).json()
    revised = door.client.patch(
        f"/api/presentation/components/{created['component_id']}",
        json={"intent": {"title": "Malaria grants to Ethiopia, revised"}},
        headers={**_HEADERS, _TOKEN: created["write_token"]},
    )
    assert revised.status_code == 200, revised.json()
    return created["component_id"], revised.json()["revision"]


@pytest.mark.parametrize("route", ["data", "card"])
@pytest.mark.parametrize("replacement", ["other-card", "new-revision"])
@pytest.mark.parametrize("revalidate", [False, True], ids=["read", "revalidate"])
def test_a_read_naming_a_card_refuses_once_a_replacement_is_served_on_the_same_frame(
    door: Door, monkeypatch: pytest.MonkeyPatch, route: str, replacement: str, revalidate: bool
):
    _hold(monkeypatch, {STORED: {"pinned": True}})
    if replacement == "other-card":
        first, then = (door.card(), 1), (door.card(), 1)
    else:
        component_id, revision = _revised(door)
        first, then = (component_id, revision - 1), (component_id, revision)
    share = door.client.post(
        "/api/presentation/shares",
        json={"cards": [{"component_id": first[0], "revision": first[1]}], "latest": True},
        headers=_HEADERS,
    ).json()
    path = f"/api/presentation/shares/{share['id']}/slots/1{'/data' if route == 'data' else ''}"

    def read(card: tuple[str, int] | None, **headers: str):
        named = _wire(STORED)
        if card is not None:
            named |= {"component_id": card[0], "revision": str(card[1])}
        return door.client.get(path, params=named, headers=headers)

    before = read(first)
    assert before.status_code == 200, before.json()
    replaced = door.client.put(
        f"/api/presentation/shares/{share['id']}",
        json={"cards": [{"component_id": then[0], "revision": then[1]}]},
        headers={_TOKEN: share["write_token"]},
    )
    assert replaced.status_code == 200, replaced.json()
    # Both cards were served on STORED, so the frame alone names either.
    assert door.slot_card(share["id"]).json()["frame"] == _wire(STORED)
    headers = {"if-none-match": before.headers["etag"]} if revalidate else {}

    pinned_old, pinned_new, frame_only = read(first, **headers), read(then), read(None)

    assert (pinned_old.status_code, pinned_old.json()["code"]) == (404, "frame_not_served")
    assert pinned_new.status_code == 200, pinned_new.json()
    assert (pinned_new.json()["component_id"], pinned_new.json()["revision"]) == then
    assert frame_only.status_code == 200, frame_only.json()
    assert (frame_only.json()["component_id"], frame_only.json()["revision"]) == then
    if route == "data":
        assert _values(pinned_new.json()) == [row["value"] for row in malaria_ethiopia_rows()]


_GONE = RetentionUnreadable(
    subject_id=STORED.spec_id, content_version=STORED.content_version, reason="no record"
)
_TAKEN_DOWN = RetentionUnreadable(
    subject_id=STORED.spec_id,
    content_version=STORED.content_version,
    reason="revoked",
    taken_down=True,
)


@pytest.mark.parametrize("route", ["data", "card"])
@pytest.mark.parametrize("if_none_match", [None, '"any"'], ids=["read", "revalidate"])
@pytest.mark.parametrize(
    ("case", "status", "code"),
    [
        ("never-served", 404, "frame_not_served"),
        ("other-card", 404, "frame_not_served"),
        ("held-until-passed", 410, "frame_expired"),
        ("no-servable-version", 410, "frame_expired"),
        ("taken-down", 404, "frame_unavailable"),
    ],
)
def test_a_read_naming_a_frame_refuses_one_the_slot_never_served_or_whose_retention_ended(
    door: Door,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    if_none_match: str | None,
    case: str,
    status: int,
    code: str,
):
    held = (_START - timedelta(days=1)).isoformat()
    stored = {"no-servable-version": _GONE, "taken-down": _TAKEN_DOWN}.get(
        case, {"pinned": False, "held_until": held}
    )
    _hold(monkeypatch, {STORED: stored, MOVED: {"pinned": True}})
    share = door.share(door.card(), latest=True)
    if case == "other-card":
        # The slot served MOVED for its first card, then a replace put another card in it.
        door.newest.answer = MOVED
        door.data(share["id"])
        door.client.put(
            f"/api/presentation/shares/{share['id']}",
            json={"cards": [{"component_id": door.card(), "revision": 1}]},
            headers={_TOKEN: share["write_token"]},
        )
    frame = MOVED if case in ("never-served", "other-card") else STORED
    headers = {} if if_none_match is None else {"if-none-match": if_none_match}

    resp = _named(door, route, share["id"], frame, **headers)

    assert (resp.status_code, resp.json()["code"], resp.json()["retry_mode"]) == (
        status,
        code,
        "do_not_retry",
    )
    assert (resp.json().get("cause") or {}).get("code") == (
        "revoked" if case == "taken-down" else None
    )
    assert resp.headers["access-control-allow-origin"] == "*"


@pytest.mark.parametrize("route", ["data", "card"])
@pytest.mark.parametrize(
    ("answer", "status", "code", "retryable"),
    [
        (DatasetsStoreUnavailable("exemplar"), 503, "service_unavailable", True),
        (RuntimeError("retention read failed"), 500, "internal_error", False),
        (None, 503, "service_unavailable", True),
    ],
    ids=["store-unavailable", "unexpected-failure", "no-snapshot-reader"],
)
def test_a_read_naming_a_frame_whose_retention_cannot_be_read_answers_its_cause_and_never_410(
    door: Door,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    answer: Exception | None,
    status: int,
    code: str,
    retryable: bool,
):
    _hold(monkeypatch, {STORED: answer})
    share = door.share(door.card(), latest=True)

    resp = _named(door, route, share["id"], STORED)

    assert (resp.status_code, resp.json()["code"], resp.json()["retryable"]) == (
        status,
        code,
        retryable,
    )


@pytest.mark.parametrize(
    ("slot_pass_on", "raced", "newest"),
    [
        (True, True, MOVED),
        (True, False, STORED),
        (False, True, STORED),
        (False, False, STORED),
    ],
    ids=["setting-on-lost", "setting-on-won", "setting-off-lost", "setting-off-won"],
)
def test_a_read_drawing_an_older_frame_after_the_slot_moved_leaves_the_history_on_the_newer(
    door: Door, monkeypatch, slot_pass_on, raced, newest
):
    """While the slot pass runs, a live slot read that drew its check's frame, STORED, while
    another writer moved the check to MOVED and recorded it, records nothing and answers on
    MOVED, so the history's newest entry, the check and the reply name one frame, and a read
    naming that frame finds it. A read no writer raced answers on the frame it records. With
    the setting off a read records and answers on its frame, as it always has."""
    if slot_pass_on:
        monkeypatch.setenv("DFO_V2_KEEPING", "1")
        monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")
    share = door.share(door.card(), latest=True)
    assert door.data(share["id"]).status_code == 200
    store = getattr(door.client.app.state, SHARES_DEPS_SLOT.name).share_store
    real = store.record_served
    record = store.read_share(share_id=share["id"])
    card = record.slots[0].card

    def moved_first(**kwargs):
        now = datetime.now(UTC)
        store.set_slot_check(
            share_id=share["id"],
            slot=1,
            card=card,
            check=SlotCheck(
                frame=MOVED,
                freshness="current",
                checked_at=now,
                next_check_at=now + timedelta(hours=1),
            ),
            read=STORED,
        )
        real(**{**kwargs, "frame": MOVED})
        monkeypatch.setattr(store, "record_served", real)
        return real(**kwargs)

    if raced:
        monkeypatch.setattr(store, "record_served", moved_first)
    monkeypatch.setattr(
        presentation_retention,
        "frame_retention",
        lambda frame_ref, *, snapshot_reader: {"pinned": True},
    )

    resp = door.data(share["id"])
    named = door.data(share["id"], spec_id=newest.spec_id, content_version=newest.content_version)

    assert resp.status_code == 200
    assert resp.json()["frame"]["content_version"] == newest.content_version
    assert named.status_code == 200, named.json()
    served = door.client.get(f"/api/presentation/shares/{share['id']}/history").json()["served"]
    assert served[0]["frame"]["content_version"] == newest.content_version
    if slot_pass_on or not raced:
        check = store.slot_check(share_id=share["id"], slot=1, card=card)
        assert check is not None and check.frame == newest


def test_a_read_whose_slot_moves_twice_during_it_answers_retryable_503(door: Door, monkeypatch):
    """While the slot pass runs, a live slot read whose check another writer moves off the
    frame it drew, on its first read and on its second, answers no frame: retryable 503 with
    `Retry-After`, and the history's newest entry is the check's frame."""
    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")
    share = door.share(door.card(), latest=True)
    assert door.data(share["id"]).status_code == 200
    store = getattr(door.client.app.state, SHARES_DEPS_SLOT.name).share_store
    real = store.record_served
    card = store.read_share(share_id=share["id"]).slots[0].card

    def moved_off(**kwargs):
        drawn = kwargs["frame"]
        moved = MOVED if drawn == STORED else STORED
        now = datetime.now(UTC)
        store.set_slot_check(
            share_id=share["id"],
            slot=1,
            card=card,
            check=SlotCheck(
                frame=moved,
                freshness="current",
                checked_at=now,
                next_check_at=now + timedelta(hours=1),
            ),
            read=drawn,
        )
        real(**{**kwargs, "frame": moved})
        return real(**kwargs)

    monkeypatch.setattr(store, "record_served", moved_off)

    resp = door.data(share["id"])

    assert resp.status_code == 503
    assert resp.json()["code"] == "service_unavailable"
    assert resp.headers["retry-after"] == "1"
    monkeypatch.setattr(store, "record_served", real)
    check = store.slot_check(share_id=share["id"], slot=1, card=card)
    served = door.client.get(f"/api/presentation/shares/{share['id']}/history").json()["served"]
    assert check is not None
    assert served[0]["frame"]["content_version"] == check.frame.content_version
