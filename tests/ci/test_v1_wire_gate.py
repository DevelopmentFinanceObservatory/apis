"""The v1 wire gate's comparison refuses every way it could pass falsely."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import httpx
import httpx2
import pytest

from scripts import v1_wire_gate as gate
from scripts.v1_wire_gate_legs import transport

CONTROL = gate.DATA / "control"


def control(label: str) -> dict:
    return json.loads((CONTROL / f"{label}.json").read_text(encoding="utf-8"))


def test_the_negative_control_fails_the_gate() -> None:
    failures, _ = gate.judge(
        gate.comparable(control("base")), gate.comparable(control("head")), masks=[], allowed={}
    )
    assert failures
    assert gate.negative_control([]) == []


def test_a_control_compared_with_itself_passes() -> None:
    base = gate.comparable(control("base"))
    assert gate.judge(base, copy.deepcopy(base), masks=[], allowed={}) == ([], [])


POINTER = "/probe/presentation-capabilities/0/body/capability_version"


@pytest.mark.parametrize(
    ("allowed", "passes"),
    [
        ({"strict": [{"pointer": POINTER, "base": "pres_946fbe691d6a35aa", "head": "x"}]}, False),
        ({"strict": [{"pointer": "/static/codes/none", "base": 1, "head": 2, "why": "w"}]}, False),
        ({"pending": [{"pointer": "/static/codes/none", "base": 1, "head": 2, "why": "w"}]}, False),
    ],
    ids=["wrong-head-value", "strict-entry-matches-nothing", "pending-leaves-real-diff"],
)
def test_allowed_differences_name_both_values(allowed: dict, passes: bool) -> None:
    failures, _ = gate.judge(
        gate.comparable(control("base")),
        gate.comparable(control("head")),
        masks=[],
        allowed=allowed,
    )
    assert (not failures) is passes


def test_an_entry_naming_both_values_allows_only_its_pointer() -> None:
    base, head = gate.comparable(control("base")), gate.comparable(control("head"))
    entries = [
        {"pointer": p, "base": left, "head": right, "why": "w"}
        for p, left, right in gate.differences(base, head)
    ]
    assert gate.judge(base, head, masks=[], allowed={"strict": entries})[0] == []
    pending = {"strict": entries, "pending": [{"pointer": "/x", "base": 1, "head": 2, "why": "w"}]}
    assert gate.judge(base, head, masks=[], allowed=pending)[0] == []
    assert gate.judge(base, head, masks=[], allowed={"strict": entries[1:]})[0]


def test_masks_are_exact_pointers() -> None:
    base, head = gate.comparable(control("base")), gate.comparable(control("head"))
    assert gate.judge(base, head, masks=["/probe/presentation-capabilities"], allowed={})[0]


TIMING = "/replay/search/*/*/body/diagnostics/timing_ms/total"


@pytest.mark.parametrize(
    ("head_timing", "masked"),
    [({"total": 9}, True), ({}, False), ({"total": "9"}, False)],
    ids=["value-differs", "member-missing", "kind-differs"],
)
def test_a_value_only_mask_ignores_the_value_and_keeps_the_member(
    head_timing: dict, masked: bool
) -> None:
    def dump(timing: dict) -> dict:
        return {"replay": {"search": {"q": [{"body": {"diagnostics": {"timing_ms": timing}}}]}}}

    failures, _ = gate.judge(
        dump({"total": 3}), dump(head_timing), masks=[], allowed={}, value_only=[TIMING]
    )
    assert (failures == []) is masked


def test_the_committed_masks_keep_the_negative_control_failing() -> None:
    masks = json.loads((gate.DATA / "masks.json").read_text(encoding="utf-8"))
    patterns = [entry["pattern"] for entry in masks["value_only"]]
    assert gate.negative_control([e["pointer"] for e in masks["exact"]], patterns) == []


@pytest.mark.parametrize("name", ["DFO_V2_IDENTITY", "DFO_ADMISSION"])
def test_an_environment_file_with_v2_behaviour_is_refused(tmp_path: Path, name: str) -> None:
    env = tmp_path / "env"
    env.write_text(f"# note\nSEARCH_GRAPH_BASE=https://g.invalid\n{name}=true\n")
    with pytest.raises(gate.GateError):
        gate.read_env(env)


def test_the_committed_inputs_are_usable() -> None:
    env = gate.read_env(gate.DATA / "env")
    corpus = gate.load_corpus(gate.DATA / "corpus")
    allowed = json.loads((gate.DATA / "differences.json").read_text(encoding="utf-8"))
    assert "PATH" not in env
    assert gate.check_corpus(corpus) == []
    assert all(row["expect"] for rows in corpus["replay"].values() for row in rows)
    assert all(entry.get("change") for entry in allowed["pending"])


def test_empty_corpus_or_leg_fails() -> None:
    assert gate.check_corpus({"probe": [], "replay": {}})
    assert gate.check_corpus({"probe": [{"id": "a"}], "replay": {"search": []}})


def dump_answering(status: int | None) -> dict:
    answer = {"error": "OSError: refused"} if status is None else {"status": status}
    return {"probe": [{"id": "a", "answers": [answer]}], "replay": {}}


@pytest.mark.parametrize(
    ("status", "expect", "fails"),
    [(200, [200], False), (503, [503], True), (None, [200], True), (404, [200], True)],
    ids=["meets", "base-5xx", "base-raises", "base-misses-expect"],
)
def test_the_base_meets_its_recorded_status(status: int | None, expect: list, fails: bool) -> None:
    corpus = {"probe": [{"id": "a", "expect": expect}], "replay": {}}
    assert bool(gate.check_base(dump_answering(status), corpus)) is fails


def recorded(url: str, response: bytes = b"{}", body: bytes = b"") -> transport.Exchanges:
    exchanges = transport.Exchanges(mode="record")
    request = httpx.Request(
        "POST", url, content=body, headers={"Authorization": "Bearer abcdefghijklmnop"}
    )
    exchanges.keep(request, httpx.Response(200, content=response, request=request))
    return exchanges


@pytest.mark.parametrize(
    ("url", "response", "body", "secrets"),
    [
        ("https://g.invalid/v2/node?key=abc", b"{}", b"", ()),
        ("https://g.invalid/v2/node", b'{"access_token": "x"}', b"", ()),
        ("https://g.invalid/v2/node", b"{}", b'{"auth": "Bearer abcdefghijkl"}', ()),
        ("https://g.invalid/v2/node", b'{"k": "AIza' + b"x" * 35 + b'"}', b"", ()),
        ("https://g.invalid/v2/node", b'{"echo": "s3cr3t-value"}', b"", ("s3cr3t-value",)),
        (
            "https://g.invalid/v2/node",
            b'{"h": "Bearer eyJhbGciOiJSUzI1NiJ9.eyJhdWQiOiJ4In0.c2ln"}',
            b"",
            (),
        ),
        (
            "https://g.invalid/v2/node",
            b'{"t": "eyJhbGciOiJSUzI1NiJ9.eyJhdWQiOiJ4In0.c2ln"}',
            b"",
            (),
        ),
    ],
    ids=[
        "url-key",
        "response-token",
        "body-bearer",
        "google-key",
        "named-secret",
        "bearer-jwt",
        "bare-jwt",
    ],
)
def test_a_recording_carrying_a_credential_is_refused(
    tmp_path: Path, url: str, response: bytes, body: bytes, secrets: tuple[str, ...]
) -> None:
    path = tmp_path / "recording.json.gz"
    with pytest.raises(transport.RecordingRefused):
        transport.save(recorded(url, response, body), path, secrets=secrets)
    assert not path.exists()


def test_a_recording_stores_no_request_header_and_replays_misses(tmp_path: Path) -> None:
    path = tmp_path / "recording.json.gz"
    transport.save(recorded("https://g.invalid/v2/node", b'{"nextToken": "n1"}'), path)
    assert b"abcdefghijklmnop" not in gzip.decompress(path.read_bytes())
    replay = transport.load(path)
    hit = replay.answer(httpx.Request("POST", "https://g.invalid/v2/node"))
    assert hit.json() == {"nextToken": "n1"}
    with pytest.raises(transport.ExchangeMiss):
        replay.answer(httpx.Request("POST", "https://g.invalid/v2/node", content=b"other"))
    assert replay.misses == ["POST https://g.invalid/v2/node other"]


NODE_URL = f"{transport.OFFLINE_GRAPH}/v2/node"


def node_body(*nodes: str) -> bytes:
    return json.dumps({"nodes": list(nodes), "property": "->name"}).encode()


def upstream(request: httpx.Request | httpx2.Request) -> dict:
    nodes = json.loads(request.content)["nodes"]
    return {"data": {node: {"name": node.upper()} for node in nodes if node != "gone"}}


@pytest.mark.parametrize("library", [httpx, httpx2], ids=["httpx", "httpx2"])
def test_a_leg_records_and_replays_through_each_http_library(
    tmp_path: Path, library: ModuleType
) -> None:
    path = tmp_path / "leg.json.gz"

    def sent(_transport: object, request: httpx.Request) -> httpx.Response:
        return library.Response(200, json=upstream(request), request=request)

    async def sent_async(_transport: object, request: httpx.Request) -> httpx.Response:
        return sent(_transport, request)

    async def read_async(nodes: tuple[str, ...]) -> object:
        async with library.AsyncClient() as client:
            return await client.post(NODE_URL, content=node_body(*nodes))

    with (
        patch.object(library.HTTPTransport, "handle_request", sent),
        patch.object(library.AsyncHTTPTransport, "handle_async_request", sent_async),
        transport.exchanges(path, mode="record") as seen,
    ):
        library.post(NODE_URL, content=node_body("a", "b"))
        asyncio.run(read_async(("c", "gone")))
    transport.save(seen, path, commits=["c0ffee"], day="2026-12-18")

    with transport.exchanges(path, mode="replay") as replay:
        exact = library.post(NODE_URL, content=node_body("a", "b"))
        regrouped = asyncio.run(read_async(("b", "c", "gone")))
        with pytest.raises(library.TransportError):
            library.post(NODE_URL, content=node_body("a", "z"))
    assert isinstance(exact, library.Response)
    assert isinstance(regrouped, library.Response)
    assert exact.json() == {"data": {"a": {"name": "A"}, "b": {"name": "B"}}}
    assert regrouped.json() == {"data": {"b": {"name": "B"}, "c": {"name": "C"}}}
    assert len(replay.misses) == 1
    with pytest.raises(transport.ExchangeMiss, match="recorded on c0ffee") as missed:
        transport.raise_for_misses(replay, "graph")
    assert "v1_wire_gate.py record" in str(missed.value)


def test_a_recording_from_another_day_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "leg.json.gz"
    transport.save(recorded(NODE_URL, b"{}"), path, commits=["c0ffee"], day="2026-12-17")
    with pytest.raises(transport.RecordingRefused, match="recorded on 2026-12-17"):
        transport.load(path, day="2026-12-18")


def test_a_recording_is_written_byte_for_byte_the_same(tmp_path: Path) -> None:
    first, second = tmp_path / "first.json.gz", tmp_path / "second.json.gz"
    for path in (first, second):
        transport.save(recorded(NODE_URL, b"{}"), path, commits=["c0ffee"], day="2026-12-18")
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes()[4:8] == b"\0\0\0\0"  # gzip mtime


CLOCK_CHECK = """
import sys
sys.path.insert(0, sys.argv[1])
from datetime import UTC, date, datetime
from v1_wire_gate_legs import clock
clock.pin("2026-03-01")
import pydantic.v1

class Row(pydantic.BaseModel):
    day: date

print(date.today(), datetime.today().date(), datetime.now(UTC).date(), datetime.utcnow().date(),
      isinstance(Row(day="2020-01-02").day, date))
"""


def test_the_pinned_clock_reads_its_day_everywhere() -> None:
    completed = subprocess.run(
        [sys.executable, "-I", "-c", CLOCK_CHECK, str(gate.PROBE.parent)],
        capture_output=True,
        text=True,
        check=True,
        # The gate's environment file sets TZ=UTC, so the local and UTC days agree.
        env={"PATH": os.environ["PATH"], "TZ": "UTC"},
    )
    assert completed.stdout.split() == [*["2026-03-01"] * 4, "True"]


def test_committed_recordings_are_gzipped_and_small() -> None:
    recordings = gate.DATA / "recordings"
    files = sorted(p for p in recordings.iterdir() if p.is_file())
    assert files
    for path in files:
        assert path.name.endswith(".json.gz") or path.name == "DAY", path.name
        if path.name != "DAY":
            assert path.stat().st_size <= transport.MAX_RECORDING_BYTES, path.name
            assert json.loads(gzip.decompress(path.read_bytes()))["exchanges"]


@pytest.mark.parametrize(
    ("stderr", "named"),
    [
        (
            "Traceback\nRuntimeError: SEARCH_BINDER=jev needs TYPESAFE_API_KEY; it is unset\n",
            "TYPESAFE_API_KEY",
        ),
        (
            "DatasetStoreConfigError: missing required env var DATASET_STORE_RUNTIME_DB_USER\n",
            "DATASET_STORE_RUNTIME_DB_USER",
        ),
    ],
    ids=["unset", "missing-required"],
)
def test_a_tree_that_fails_to_start_names_the_missing_setting(stderr: str, named: str) -> None:
    first = gate.startup_failure(Path("/tree"), "dump", 2, stderr).splitlines()[0]
    assert first.endswith(f"[missing setting: {named}]")


def test_a_seed_step_writes_from_the_first_answer_and_answers_nothing() -> None:
    from scripts import v1_wire_gate_probe as probe

    class Client:
        def request(self, method: str, path: str, **_: object) -> httpx.Response:
            return httpx.Response(200, json={"id": "s1", "path": path})

    seeded = []
    rows = probe.answer_all(
        Client(),
        [
            {
                "id": "taken-down",
                "method": "POST",
                "path": "/make",
                "then": [
                    {"seed": "revoke", "fields": {"subject_id": "{/body/id}"}},
                    {"method": "GET", "path": "/read/{/body/id}"},
                ],
            }
        ],
        lambda name, fields: seeded.append((name, fields)),
    )
    assert seeded == [("revoke", {"subject_id": "s1"})]
    assert [answer["body"]["path"] for answer in rows[0]["answers"]] == ["/make", "/read/s1"]


@pytest.mark.parametrize("library", [httpx, httpx2], ids=["httpx", "httpx2"])
def test_a_recording_resends_a_dropped_connection(tmp_path: Path, library: ModuleType) -> None:
    sent = []

    def flaky(_transport: object, request: httpx.Request) -> httpx.Response:
        sent.append(request.url)
        if len(sent) == 1:
            raise library.RemoteProtocolError("Server disconnected", request=request)
        return library.Response(200, json=upstream(request), request=request)

    with (
        patch.object(library.HTTPTransport, "handle_request", flaky),
        patch.object(transport.time, "sleep", lambda _seconds: None),
        transport.exchanges(tmp_path / "leg.json.gz", mode="record") as seen,
    ):
        answered = library.post(NODE_URL, content=node_body("a"))
    assert answered.json() == {"data": {"a": {"name": "A"}}}
    assert len(sent) == 2
    assert len(seen.stored) == 1


def leaf_dump(value: object) -> dict:
    return {"probe": {"a": [{"body": {"value": value}}]}}


@pytest.mark.parametrize(
    ("left", "right"),
    [(0, False), (1, True), (1, 1.0), (2024, 2024.0), (None, False)],
    ids=["zero-false", "one-true", "int-float", "year-float", "null-false"],
)
def test_leaves_compare_on_json_kind_and_value(left: object, right: object) -> None:
    failures, _ = gate.judge(leaf_dump(left), leaf_dump(right), masks=[], allowed={})
    assert failures


STRICT = {"pointer": "/probe/a/0/body/value", "base": 1, "head": 2, "why": "w"}


def test_a_strict_entry_whose_head_value_the_base_holds_has_landed() -> None:
    failures, notes = gate.judge(leaf_dump(2), leaf_dump(2), masks=[], allowed={"strict": [STRICT]})
    assert failures == []
    assert any(note.startswith("landed, ignored") for note in notes)


def test_a_strict_entry_matching_nothing_while_the_base_holds_its_base_value_is_stale() -> None:
    failures, _ = gate.judge(leaf_dump(1), leaf_dump(1), masks=[], allowed={"strict": [STRICT]})
    assert failures == [
        "stale strict entry /probe/a/0/body/value: matches nothing, and the base still "
        "holds its recorded base value"
    ]


def test_a_landed_entry_allows_no_other_change() -> None:
    failures, _ = gate.judge(leaf_dump(2), leaf_dump(1), masks=[], allowed={"strict": [STRICT]})
    assert failures and failures[0].startswith("difference at /probe/a/0/body/value")


def coverage_dump(*operations: str) -> dict:
    paths: dict = {}
    for operation in operations:
        method, path = operation.split(" ", 1)
        paths.setdefault(path, {})[method.lower()] = {}
    return {"static": {"deployed": {"openapi": {"paths": paths}}}}


def test_every_served_v1_operation_needs_a_request_or_a_reason() -> None:
    dump = coverage_dump("GET /api/x/{id}", "POST /api/y", "GET /v2/z")
    corpus = {
        "probe": [
            {
                "method": "POST",
                "path": "/api/q",
                "then": [{"method": "GET", "path": "/api/x/{/body/id}"}],
            }
        ],
        "replay": {},
    }
    assert gate.coverage_failures(dump, corpus, {}) == [
        "v1 operation POST /api/y has no corpus request and no reason"
    ]
    assert gate.coverage_failures(dump, corpus, {"POST /api/y": "why"}) == []
    assert gate.coverage_failures(dump, corpus, {"POST /api/y": "w", "GET /api/x/{id}": "w"}) == [
        "uncovered.json lists GET /api/x/{id}, which the corpus covers"
    ]
    assert gate.coverage_failures(dump, corpus, {"POST /api/y": "w", "GET /api/gone": "w"}) == [
        "uncovered.json lists GET /api/gone, which the base does not serve"
    ]


def test_the_committed_corpus_covers_or_explains_each_listed_operation() -> None:
    uncovered = json.loads((gate.DATA / "uncovered.json").read_text(encoding="utf-8"))
    assert all(why.strip() for why in uncovered["operations"].values())


def test_input_changes_name_each_changed_gate_input(tmp_path: Path) -> None:
    base = tmp_path / "base"
    (base / "scripts").mkdir(parents=True)
    assert gate.input_changes(base, gate.DATA.parent.parent) == [
        "the base tree has no v1 wire gate: every gate input is new in the head"
    ]
    import shutil

    shutil.copytree(gate.DATA, base / "scripts" / "v1_wire_gate_data")
    masks = base / "scripts" / "v1_wire_gate_data" / "masks.json"
    document = json.loads(masks.read_text(encoding="utf-8"))
    removed = document["value_only"].pop(0)["pattern"]
    masks.write_text(json.dumps(document), encoding="utf-8")
    lines = gate.input_changes(base, gate.DATA.parent.parent)
    assert f"mask added: value-only {removed}" in lines
    assert any(line.startswith("gate code changed: scripts/v1_wire_gate.py") for line in lines)


def fake_tree(root: Path, catalogue: str = "same") -> Path:
    fixture = root / gate.SHARED_FIXTURES[0]
    fixture.parent.mkdir(parents=True)
    fixture.write_text(catalogue, encoding="utf-8")
    return root


def test_main_fails_on_a_leg_error_in_either_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dump = control("base") | {"leg_errors": {"search": "Traceback\nExchangeMiss: 1 replay misses"}}

    def run_probe(_tree: Path, _env: object, _home: Path, mode: str, *args: str) -> None:
        if mode == "dump":
            Path(args[-1]).write_text(json.dumps(dump), encoding="utf-8")

    monkeypatch.setattr(gate, "run_probe", run_probe)
    trees = [fake_tree(tmp_path / name) for name in ("base", "head")]
    assert gate.main([str(trees[0]), str(trees[1])]) == 1
    out = capsys.readouterr().out
    assert "FAIL base leg search failed: ExchangeMiss: 1 replay misses" in out
    assert "FAIL head leg search failed" in out


def test_main_fails_when_the_shared_fixture_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gate, "run_probe", lambda *_: pytest.fail("ran a probe"))
    base, head = fake_tree(tmp_path / "base"), fake_tree(tmp_path / "head", "other")
    assert gate.main([str(base), str(head)]) == 1
    assert "shared fixture differs between the trees" in capsys.readouterr().out


def test_a_probe_that_exits_non_zero_is_a_gate_error(tmp_path: Path) -> None:
    python = tmp_path / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\necho 'RuntimeError: boom' >&2\nexit 2\n", encoding="utf-8")
    python.chmod(0o755)
    with pytest.raises(
        gate.GateError, match=r"probe dump failed .* \(exit 2\): RuntimeError: boom"
    ):
        gate.run_probe(tmp_path, {}, tmp_path, "dump")


def test_a_miss_the_app_swallows_still_fails_the_leg(tmp_path: Path) -> None:
    path = transport.recording_path(tmp_path, "leg")
    transport.save(recorded(NODE_URL, b"{}"), path, commits=["c0ffee"], day="2026-12-18")
    # The miss surfaces on leaving the recording, after the app absorbed the read failure.
    with (
        pytest.raises(transport.ExchangeMiss, match="replay missed"),
        transport.leg_recording(tmp_path, "leg", recording=False),
        contextlib.suppress(httpx.TransportError),
    ):
        httpx.post(NODE_URL, content=b"unrecorded")


def test_a_database_leg_without_its_server_settings_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.v1_wire_gate_legs import stores

    for name in ("V1_WIRE_GATE_PG_HOST", "V1_WIRE_GATE_PG_PORT", "V1_WIRE_GATE_PG_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="database leg needs V1_WIRE_GATE_PG_HOST"):
        stores.server()


def test_a_connection_the_app_absorbs_fails_the_leg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket
    import types

    from fastapi import FastAPI

    monkeypatch.syspath_prepend(str(gate.PROBE.parent))
    from scripts import v1_wire_gate_probe as probe

    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, getattr(socket.socket, name))
    for name in ("getaddrinfo", "create_connection"):
        monkeypatch.setattr(socket, name, getattr(socket, name))
    probe.deny_network()

    app = FastAPI()

    @app.get("/read")
    def read() -> dict:
        try:
            socket.create_connection(("203.0.113.9", 443), timeout=1)
        except OSError:
            return {"fallback": True}
        return {"fallback": False}

    leg = types.SimpleNamespace(SURFACES=frozenset())
    import v1_wire_gate_legs
    import v1_wire_gate_legs.transport as legs_transport

    monkeypatch.setattr(v1_wire_gate_legs, "leg_module", lambda _name: leg)
    monkeypatch.setattr(probe, "deployed_app", lambda: app)
    monkeypatch.setattr(
        probe, "corpus_rows", lambda *_: [{"id": "r", "method": "GET", "path": "/read"}]
    )
    monkeypatch.setattr(legs_transport.ACTIVITY, "settle", lambda **_: True)
    with pytest.raises(ConnectionRefusedError, match=r"203\.0\.113\.9"):
        probe.replay_leg(tmp_path, tmp_path, "leg", recording=False)


def test_a_fetch_step_answers_the_digest_of_each_zip_member() -> None:
    import hashlib
    import io
    import zipfile

    from scripts import v1_wire_gate_probe as probe

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("data.csv", "a,b\n1,2\n")
    zipped = buffer.getvalue()

    class Client:
        def request(self, method: str, path: str, **_: object) -> httpx.Response:
            return httpx.Response(200, json={"url": "/files/z"})

        def get(self, path: str) -> httpx.Response:
            assert path == "/files/z"
            return httpx.Response(200, content=zipped, headers={"content-type": "application/zip"})

    rows = probe.answer_all(
        Client(), [{"id": "m", "method": "POST", "path": "/m", "then": [{"fetch": "{/body/url}"}]}]
    )
    fetched = rows[0]["answers"][1]
    assert fetched["sha256"] == hashlib.sha256(zipped).hexdigest()
    assert fetched["members"] == {"data.csv": hashlib.sha256(b"a,b\n1,2\n").hexdigest()}
    corpus = {
        "probe": [{"method": "POST", "path": "/m", "then": [{"fetch": "/files/{/body/x}"}]}],
        "replay": {},
    }
    assert ("GET", "/files/*") in gate.corpus_requests(corpus)
