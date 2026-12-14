"""Tests for tools/capture_client_contract.py.

The recorder's client reproduces each packaged record from the record's own
steps and responses, every derived record follows from its parent, and the
writers keep the kit's JSON formatting. No test reaches the network: a fake
transport serves the recorded responses, and the Parquet shape reader is
replaced, so rows and columns are the one part of a dataset outcome these
tests leave to the recording.

Run with: uv run --with jsonschema --with pyarrow --with pytest pytest tools/tests -q
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

_MODULE_PATH = Path(__file__).resolve().parent.parent / "capture_client_contract.py"
_spec = importlib.util.spec_from_file_location("capture_client_contract", _MODULE_PATH)
capture = importlib.util.module_from_spec(_spec)
sys.modules["capture_client_contract"] = capture
_spec.loader.exec_module(capture)

SCENARIOS = capture.PACKAGE_DIR / "scenarios"
ACTIONS = capture.load_actions(capture.PACKAGE_DIR)
CLIENT_CODES = capture.load_client_codes(capture.PACKAGE_DIR)
RULES = capture.load_client_rules(capture.PACKAGE_DIR)


def _load(name: str) -> dict[str, Any]:
    return json.loads((SCENARIOS / f"{name}.json").read_text(encoding="utf-8"))


def _records(kind: str) -> list[str]:
    return sorted(
        p.stem
        for p in SCENARIOS.glob("*.json")
        if json.loads(p.read_text(encoding="utf-8"))["origin"]["kind"] == kind
    )


def _shape(data: bytes) -> capture.ServedTable:
    return capture.ServedTable(("column",), len(data), {})


def _without_shapes(expect: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expect = copy.deepcopy(expect)
    for outcome in expect:
        if "dataset" in outcome:
            dataset = outcome["dataset"]
            del dataset["rows"], dataset["columns"]
            for entry in dataset.get("part_rows", []):
                del entry["rows"]
    return expect


def test_every_record_has_a_definition_and_every_definition_a_record() -> None:
    for kind, definitions in (
        ("recorded", capture.RECORDED),
        ("synthetic", capture.SYNTHETIC),
    ):
        assert sorted(d.name for d in definitions) == _records(kind)


@pytest.mark.parametrize("name", _records("recorded"))
def test_the_recorder_reproduces_each_record_from_its_steps(name: str) -> None:
    record = _load(name)
    served = capture.Served(record, SCENARIOS)
    recorder = capture.Recorder(name, served.base_url, served)
    session = capture.Session(
        recorder, ACTIONS, CLIENT_CODES, RULES, read_shape=_shape, sleep=lambda _: None
    )
    capture.drive(session, record["call"])
    assert served.pending == [], "the client skipped a recorded exchange"
    assert session.call == record["call"]
    assert recorder.exchanges == record["exchanges"]
    assert _without_shapes(session.expect) == _without_shapes(record["expect"])


def test_a_recorder_keeps_bodies_redacts_signed_urls_and_names_the_commit() -> None:
    signed = "https://storage.example/bucket/sha256%3Aab?X-Goog-Algorithm=GOOG4&X-Goog-Signature=f00"
    replies = [
        capture.Response(
            302,
            {
                "location": signed,
                "x-dfo-commit": "a" * 40,
                "x-dfo-trace-id": "t" * 32,
                "server": "x",
            },
            b"",
        ),
        capture.Response(
            200, {"content-type": "application/vnd.apache.parquet"}, b"PAR1"
        ),
        capture.Response(
            200, {"content-type": "application/vnd.apache.parquet"}, b"PAR2"
        ),
    ]
    sent: list[Mapping[str, str]] = []

    def transport(method: str, url: str, **kwargs: Any) -> Any:
        sent.append(kwargs["headers"])
        return replies.pop(0)

    recorder = capture.Recorder("some-name", "http://127.0.0.1:8000/api", transport)
    location = recorder.origin("GET", "/api/datasets/x/y/files/z").headers["location"]
    recorder.external(location)
    recorder.external(location)
    redacted = "https://storage.example/bucket/sha256%3Aab?X-Goog-Signature=redacted"
    assert recorder.exchanges[0]["response"] == {
        "status": 302,
        "headers": {"location": redacted, "x-dfo-trace-id": "t" * 32},
    }
    assert recorder.exchanges[1]["request"] == {"method": "GET", "url": redacted}
    assert [e["response"]["body_file"] for e in recorder.exchanges[1:]] == [
        "some-name.parquet",
        "some-name-2.parquet",
    ]
    assert recorder.bodies == {
        "some-name.parquet": b"PAR1",
        "some-name-2.parquet": b"PAR2",
    }
    assert recorder.commits == {"a" * 40}
    assert sent[1:] == [{}, {}]


@pytest.mark.parametrize(
    ("headers", "refused"),
    [
        ({}, True),
        ({"cache-control": "no-store"}, True),
        ({"cache-control": "public, max-age=60"}, False),
        ({"x-dfo-trace-id": "t" * 32}, False),
    ],
    ids=["untraced", "untraced-private", "shared-cacheable", "traced"],
)
def test_a_recorder_refuses_an_api_response_without_a_trace_id(
    headers: dict[str, str], refused: bool
) -> None:
    """The server sends x-dfo-trace-id on every API response but a
    shared-cacheable one, so a recording that lacks it would hold an
    exchange the server did not make."""
    reply = capture.Response(
        200, {"content-type": "application/json", **headers}, b"{}"
    )
    recorder = capture.Recorder(
        "some-name", "http://127.0.0.1:8000/api", lambda *_, **__: reply
    )
    if refused:
        with pytest.raises(SystemExit, match="x-dfo-trace-id"):
            recorder.api("GET", "/search/healthz")
    else:
        assert recorder.api("GET", "/search/healthz").status == 200


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "https://storage.googleapis.com/b/o?X-Goog-Algorithm=A&X-Goog-Signature=s",
            "https://storage.googleapis.com/b/o?X-Goog-Signature=redacted",
        ),
        (
            "https://storage.googleapis.com/b/o?GoogleAccessId=sa%40p.iam.gserviceaccount.com&Signature=s",
            "https://storage.googleapis.com/b/o?X-Goog-Signature=redacted",
        ),
        (
            "https://storage.googleapis.com/b/o",
            "https://storage.googleapis.com/b/o?X-Goog-Signature=redacted",
        ),
        (
            "/api/datasets/operations/op_1?page=2",
            "/api/datasets/operations/op_1?page=2",
        ),
        (
            "http://127.0.0.1:19493/__e2e__/blob/e2e-working/sha256:ab?response_type=x",
            "https://storage.googleapis.com/e2e-working/sha256%3Aab?X-Goog-Signature=redacted",
        ),
    ],
    ids=["v4-signed", "v2-signed", "no-query", "root-relative", "local-blob"],
)
def test_every_absolute_url_loses_its_query(url: str, expected: str) -> None:
    assert capture.redact_external_url(url) == expected


@pytest.mark.parametrize(
    ("location", "refused"),
    [
        ("http://127.0.0.1:19493/__e2e__/blob/b/o?X-Goog-Signature=redacted", True),
        ("http://localhost:19493/b/o?X-Goog-Signature=redacted", True),
        ("http://127.0.0.1:4443/b/o?X-Goog-Signature=redacted", True),
        ("http://127.0.0.1/b/o?X-Goog-Signature=redacted", True),
        ("http://storage.googleapis.com/b/o?X-Goog-Signature=redacted", True),
        ("https://storage.googleapis.com/b/o?X-Goog-Signature=redacted", False),
        ("http://127.0.0.1:19493/api/datasets/operations/op_1", False),
        ("/api/datasets/operations/op_1", False),
    ],
    ids=[
        "local-signed-url",
        "localhost-alias",
        "other-port",
        "no-port",
        "storage-over-http",
        "storage-url",
        "api-route-under-the-base-url",
        "root-relative",
    ],
)
def test_a_record_whose_signed_url_names_the_local_host_is_refused(
    location: str, refused: bool
) -> None:
    exchange = {
        "request": {"method": "GET", "path": "/datasets/s/v/file"},
        "response": {"status": 302, "headers": {"location": location}},
    }
    record = {"name": "s", "exchanges": [exchange]}
    base_url = "http://127.0.0.1:19493/api"
    if refused:
        with pytest.raises(SystemExit, match="where a record's absolute URL names"):
            capture._refuse_local_host(record, base_url)
    else:
        capture._refuse_local_host(record, base_url)


@pytest.mark.parametrize("name", _records("synthetic"))
def test_each_derived_record_follows_from_its_parent(name: str) -> None:
    record = _load(name)
    definition = next(d for d in capture.SYNTHETIC if d.name == name)
    parent = _load(record["origin"]["derived_from"])
    ctx = capture.Context(
        capture.DEV_BASE_URL,
        capture.Served(parent, SCENARIOS),
        ACTIONS,
        CLIENT_CODES,
        RULES,
    )
    derived = definition.derive(copy.deepcopy(parent), ctx)
    assert record["origin"]["edit"] == definition.edit
    assert record["call"] == derived.call
    assert record["exchanges"] == derived.exchanges
    assert record["expect"] == derived.expect


def test_an_offline_rederivation_rewrites_only_the_expect(tmp_path: Path) -> None:
    name = "answer-declined"
    for path in SCENARIOS.glob(f"{name}*"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    stale = _load(name)
    stale["expect"][1]["error"]["code"] = None
    capture.write_record(tmp_path, stale, {})
    ctx = capture.Context(
        capture.DEV_BASE_URL,
        capture._offline,
        ACTIONS,
        CLIENT_CODES,
        RULES,
        read_shape=_shape,
    )
    capture.rederive_recorded(name, ctx, tmp_path)
    fresh = (tmp_path / f"{name}.json").read_text(encoding="utf-8")
    assert fresh == (SCENARIOS / f"{name}.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("named", ["symlink", "parent", "absolute"])
def test_an_offline_rederivation_refuses_a_body_file_outside_its_directory(
    tmp_path: Path, named: str
) -> None:
    """A body file that is a symlink, or a name that leaves the scenarios
    directory, is refused before its bytes are read into a record."""
    name = "answer-definite-fetch"
    scenarios, outside = tmp_path / "scenarios", tmp_path / "outside.parquet"
    scenarios.mkdir()
    for path in SCENARIOS.glob(f"{name}.*"):
        (scenarios / path.name).write_bytes(path.read_bytes())
    body = scenarios / f"{name}.parquet"
    body.rename(outside)
    body_file = {
        "symlink": body.name,
        "parent": f"../{outside.name}",
        "absolute": str(outside),
    }[named]
    if named == "symlink":
        body.symlink_to(outside)
    record = scenarios / f"{name}.json"
    stale = json.loads(record.read_text(encoding="utf-8"))
    for exchange in stale["exchanges"]:
        if "body_file" in exchange["response"]:
            exchange["response"]["body_file"] = body_file
    record.write_text(json.dumps(stale), encoding="utf-8")
    ctx = capture.Context(
        capture.DEV_BASE_URL,
        capture._offline,
        ACTIONS,
        CLIENT_CODES,
        RULES,
        read_shape=_shape,
    )
    with pytest.raises(SystemExit) as refused:
        capture.rederive_recorded(name, ctx, scenarios)
    message = str(refused.value)
    assert f"body file {body_file!r}" in message
    assert "record it live" not in message
    assert json.loads(record.read_text(encoding="utf-8")) == stale
    assert body.is_symlink() == (named == "symlink")


def test_a_writer_refuses_a_symlinked_body_file(tmp_path: Path) -> None:
    outside = tmp_path / "outside.parquet"
    outside.write_bytes(b"outside")
    scenarios = tmp_path / "scenarios"
    scenarios.mkdir()
    (scenarios / "s.parquet").symlink_to(outside)
    record = {"name": "s", "exchanges": [{"response": {"body_file": "s.parquet"}}]}
    with pytest.raises(ValueError, match="symlink"):
        capture.write_record(scenarios, record, {"s.parquet": b"new"})
    assert outside.read_bytes() == b"outside"
    assert sorted(p.name for p in scenarios.iterdir()) == ["s.parquet"]


def _sources_transport(
    mark: Callable[[list[dict[str, Any]]], None],
    sibling: Callable[[dict[str, Any]], None] = lambda part: None,
) -> tuple[Callable[..., Any], list[Any]]:
    """A transport that answers the sources question as recorded and the
    two-part question with that part twice, each click with the answer
    clicked on after `mark` edits part 0's sources and, in the two-part
    click, `sibling` edits part 1, and the request bodies it was sent."""
    first = _load("search-sources-offered")["exchanges"][0]["response"]
    two = copy.deepcopy(first["json"])
    two["parts"].append(copy.deepcopy(two["parts"][0]))
    replies = []
    for asked in (first["json"], two):
        clicked = copy.deepcopy(asked)
        mark(clicked["parts"][0]["sources"])
        if len(clicked["parts"]) > 1:
            sibling(clicked["parts"][1])
        replies += [asked, clicked]
    headers = {**first["headers"], "x-dfo-commit": "a" * 40}
    sent: list[Any] = []

    def transport(method: str, url: str, *, body: bytes | None, **_: Any) -> Any:
        sent.append(json.loads(body) if body else None)
        return capture.Response(200, headers, json.dumps(replies.pop(0)).encode())

    return transport, sent


def _mark_current(key: str) -> Callable[[list[dict[str, Any]]], None]:
    def mark(rows: list[dict[str, Any]]) -> None:
        for row in rows:
            row["current"] = row["key"] == key
            if row["current"]:
                row.pop("request", None)

    return mark


_SOURCES_RECORDED = next(
    d for d in capture.RECORDED if d.name == "search-sources-offered"
)
_CLICKED = "provenance/OECDCreditorReportingSystem"


def test_a_click_on_an_offered_row_records_and_rederives(tmp_path: Path) -> None:
    """The click posts the row's request unchanged, the record keeps it as a
    follow_source step, and an offline run derives the same outcome again."""
    transport, sent = _sources_transport(_mark_current(_CLICKED))
    ctx = capture.Context(capture.DEV_BASE_URL, transport, ACTIONS, CLIENT_CODES, RULES)
    capture.record_recorded(_SOURCES_RECORDED, ctx, tmp_path)
    path = tmp_path / "search-sources-offered.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    rows = record["exchanges"][0]["response"]["json"]["parts"][0]["sources"]
    row = next(r for r in rows if r["key"] == _CLICKED)
    assert sent[1] == {"schema_version": 1, "input": row["request"]}
    assert record["call"][1] == {"op": "follow_source", "part": 0, "source": _CLICKED}
    followed = {"current_source": _CLICKED, "changed_parts": []}
    assert record["expect"][1]["answer"]["followed"] == followed
    assert record["call"][3] == {"op": "follow_source", "part": 0, "source": _CLICKED}
    assert record["expect"][3]["answer"]["followed"] == followed

    written = path.read_text(encoding="utf-8")
    record["expect"][1]["answer"]["followed"]["current_source"] = None
    capture.write_record(tmp_path, record, {})
    offline = capture.Context(
        capture.DEV_BASE_URL, capture._offline, ACTIONS, CLIENT_CODES, RULES
    )
    capture.rederive_recorded("search-sources-offered", offline, tmp_path)
    assert path.read_text(encoding="utf-8") == written


def _other_spec(part: dict[str, Any]) -> None:
    spec_id = "spec_" + "9" * 32
    part["spec"]["spec_id"] = part["spec"]["definition"]["spec_id"] = spec_id


@pytest.mark.parametrize(
    ("mark", "sibling", "refusal"),
    [
        (lambda rows: None, lambda part: None, "is the part's current source"),
        (_mark_current(_CLICKED), _other_spec, "part 1 is untouched"),
    ],
    ids=["old-source-kept", "sibling-spec-changed"],
)
def test_a_click_that_misses_its_row_or_moves_a_sibling_is_not_recorded(
    tmp_path: Path,
    mark: Callable[[list[dict[str, Any]]], None],
    sibling: Callable[[dict[str, Any]], None],
    refusal: str,
) -> None:
    transport, _ = _sources_transport(mark, sibling)
    ctx = capture.Context(capture.DEV_BASE_URL, transport, ACTIONS, CLIENT_CODES, RULES)
    with pytest.raises(capture.ShapeError, match=refusal):
        capture.record_recorded(_SOURCES_RECORDED, ctx, tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("canned_request", "method", "path", "body"),
    [
        pytest.param(
            {"method": "GET", "path": "/datasets/a"},
            "GET",
            "/datasets/b",
            None,
            id="other-path",
        ),
        pytest.param(
            {
                "method": "POST",
                "path": "/search",
                "json": {"holds_multilaterals": True},
            },
            "POST",
            "/search",
            {"holds_multilaterals": 1},
            id="a-number-for-a-boolean",
        ),
    ],
)
def test_a_recorder_refuses_a_request_that_is_not_the_next_canned_one(
    canned_request: dict[str, Any], method: str, path: str, body: Any
) -> None:
    def transport(method: str, url: str, **kwargs: Any) -> Any:
        raise AssertionError(f"{method} {url} reached the network")

    canned = [{"request": canned_request, "response": {"status": 200}}]
    recorder = capture.Recorder("s", capture.DEV_BASE_URL, transport, canned=canned)
    with pytest.raises(SystemExit, match="is not the canned request"):
        recorder.api(method, path, body)


def test_a_served_record_refuses_a_number_where_it_holds_a_boolean() -> None:
    record = {
        "name": "s",
        "origin": {},
        "exchanges": [
            {
                "request": {
                    "method": "POST",
                    "path": "/search",
                    "json": {"holds_multilaterals": True},
                },
                "response": {"status": 200},
            }
        ],
    }
    served = capture.Served(record, SCENARIOS)
    with pytest.raises(ValueError, match="is not the next exchange"):
        served(
            "POST",
            capture.DEV_BASE_URL + "/search",
            body=b'{"holds_multilaterals": 1}',
            headers={},
            timeout=1,
        )


def test_a_recorded_scenario_answered_by_a_canned_exchange_is_refused(
    tmp_path: Path,
) -> None:
    canned = {
        "request": {"method": "GET", "path": "/datasets/a"},
        "response": {"status": 200, "json": {}},
    }

    def run(s: Any, ctx: Any) -> None:
        s.recorder.canned = [canned]
        s.recorder.api("GET", "/datasets/a")

    def transport(method: str, url: str, **kwargs: Any) -> Any:
        raise AssertionError(f"{method} {url} reached the network")

    definition = capture.Recorded("s", "None.", run)
    ctx = capture.Context(capture.DEV_BASE_URL, transport, ACTIONS, CLIENT_CODES, RULES)
    with pytest.raises(SystemExit, match="1 were canned"):
        capture.record_recorded(definition, ctx, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_synthetic_derivation_makes_no_request(tmp_path: Path) -> None:
    (tmp_path / "parent.json").write_text(json.dumps({"exchanges": []}))

    def derive(parent: dict[str, Any], ctx: Any) -> Any:
        ctx.session("synthetic").search("anything")

    def transport(method: str, url: str, **kwargs: Any) -> Any:
        raise AssertionError(f"{method} {url} reached the network")

    definition = capture.Synthetic("s", "parent", "None.", "None.", derive)
    ctx = capture.Context(capture.DEV_BASE_URL, transport, ACTIONS, CLIENT_CODES, RULES)
    with pytest.raises(SystemExit, match="makes no request"):
        capture.record_synthetic(definition, ctx, tmp_path)


def test_a_renamed_strict_field_ends_the_call_at_the_build() -> None:
    record = _load("fetch-renamed-strict-field")
    response = record["exchanges"][-1]["response"]
    manifest = response["json"]
    assert "content_version" not in manifest
    assert "contentVersion" in manifest
    assert record["expect"][-1] == {
        "error": {
            "class": "ContractError",
            "code": "contract_violation",
            "trace_id": response["headers"]["x-dfo-trace-id"],
        }
    }


@pytest.mark.parametrize(
    ("timed_out", "status", "reason", "expected"),
    [
        (False, "no_data", "variable_not_resolved", "not_understood"),
        (True, "no_data", "variable_not_resolved", "not_understood"),
        (False, "no_data", "timed_out", "timed_out"),
        (False, "unsupported", "variable_not_resolved", "unsupported"),
        (False, "deferred", "variable_not_resolved", "unknown"),
    ],
)
def test_a_part_without_a_reading_is_a_gap_of_its_kind(
    timed_out: bool, status: str, reason: str, expected: str
) -> None:
    body = copy.deepcopy(
        _load("answer-mixed-fetch-raises")["exchanges"][0]["response"]["json"]
    )
    body["diagnostics"]["timed_out"] = timed_out
    body["parts"][1]["status"] = status
    body["parts"][1]["no_data"]["reason"] = reason
    gaps = capture.answer_gaps(
        capture.answer_from_body(body), capture.gap_kinds(ACTIONS)
    )
    assert gaps == [{"part": 1, "kind": expected, "options": 0}]


def test_several_members_stack_with_a_part_column_first() -> None:
    """The stacked columns follow `part` in the reading-order rule's order,
    the reading columns first and `stat_var` last."""
    member = capture.Member(
        [],
        {"spec_id": "spec_a"},
        "cv_a",
        "A.",
        "sha256:a",
        2,
        ["stat_var", "x", "value"],
    )
    left_out = {"spec_id": "spec_b", "role": "financingProvider", "entities": ["x"]}
    other = capture.Member(
        [],
        {"spec_id": "spec_b"},
        "cv_b",
        "B.",
        "sha256:b",
        3,
        ["y", "z"],
        party_totals=[left_out],
    )
    unnamed = capture.Member(
        ["p", "q"],
        {"spec_id": "spec_b"},
        "cv_b",
        "B.",
        "sha256:b",
        3,
        ["value", "time_period"],
    )
    dataset = capture.dataset_outcome([member, unnamed], RULES.reading)["dataset"]
    assert dataset["columns"] == ["part", "time_period", "value", "x", "stat_var"]
    assert dataset["rows"] == 5
    assert dataset["part_rows"] == [
        {"part": "A.", "rows": 2},
        {"part": "p; q", "rows": 3},
    ]
    alone = capture.dataset_outcome([other], RULES.reading)["dataset"]
    assert "part_rows" not in alone
    assert alone["party_totals_left_out"] == [left_out]
    assert "party_totals_left_out" not in dataset
    columns = capture.dataset_outcome([member], RULES.reading)["dataset"]["columns"]
    assert columns == ["value", "x", "stat_var"]


@pytest.mark.parametrize(
    "path",
    [
        capture.PACKAGE_DIR / "served" / "openapi.json",
        capture.PACKAGE_DIR / "served" / "SOURCE.json",
        SCENARIOS / "answer-definite-fetch.json",
    ],
)
def test_the_writer_keeps_the_kit_json_formatting(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert capture.dump_json(json.loads(text)) == text


def test_a_rewritten_record_drops_the_body_files_it_no_longer_names(
    tmp_path: Path,
) -> None:
    def record(*body_files: str) -> dict[str, Any]:
        exchanges = [{"response": {"status": 200, "body_file": f}} for f in body_files]
        return {"name": "s", "exchanges": exchanges}

    capture.write_record(
        tmp_path,
        record("s.parquet", "s-2.parquet"),
        {"s.parquet": b"1", "s-2.parquet": b"2"},
    )
    (tmp_path / "s-other.parquet").write_bytes(b"kept")
    (tmp_path / "parent.parquet").write_bytes(b"kept")
    capture.write_record(
        tmp_path, record("s.parquet", "parent.parquet"), {"s.parquet": b"3"}
    )
    capture.write_record(tmp_path, record("s.parquet"), {"s.parquet": b"3"})
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "parent.parquet",
        "s-other.parquet",
        "s.json",
        "s.parquet",
    ]
    assert (tmp_path / "s.parquet").read_bytes() == b"3"


def test_the_capture_environment_takes_nothing_else_from_the_caller() -> None:
    caller = {
        "PATH": "/bin",
        "HOME": "/home/x",
        "DFO_DATASETS_SURFACE": "0",
        "GEMINI_API_KEY": "k",
    }
    env = capture.capture_env(caller)
    assert env["DFO_DATASETS_SURFACE"] == "1"
    assert "GEMINI_API_KEY" not in env
    assert env["PATH"] == "/bin"


def _checkout(path: Path) -> Path:
    """A git checkout with one committed file."""

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True)

    git("init", "-q")
    (path / "f").write_text("a", encoding="utf-8")
    git("add", "f")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "f")
    return path


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        (
            lambda p: (p / "f").write_text("b", encoding="utf-8"),
            "uncommitted changes or untracked files",
        ),
        (
            lambda p: (p / "stray.py").write_text("", encoding="utf-8"),
            "uncommitted changes or untracked files",
        ),
    ],
    ids=["tracked-change", "untracked-file"],
)
def test_a_checkout_that_is_not_its_commit_is_refused(
    tmp_path: Path, change: Callable[[Path], None], refusal: str
) -> None:
    checkout = _checkout(tmp_path)
    change(checkout)
    with pytest.raises(SystemExit, match=refusal):
        capture.capture_openapi(checkout)


def test_an_environment_out_of_step_with_the_lock_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """uv reports the environment differs, so nothing runs in it."""
    checkout = _checkout(tmp_path)
    run = subprocess.run
    commands: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: Any) -> Any:
        if args[0] != "uv":
            return run(args, **kwargs)
        commands.append(args)
        return subprocess.CompletedProcess(args, 1, "", "Would install 3 packages")

    monkeypatch.setattr(capture.subprocess, "run", fake_run)
    with pytest.raises(SystemExit, match=r"differs from its uv\.lock"):
        capture.capture_openapi(checkout)
    (command,) = commands
    assert command[:2] == ["uv", "sync"]
    assert {"--frozen", "--check"} <= set(command)
    assert {a for a in command if a.startswith("--extra=")} == {
        f"--extra={e}" for e in ("eval", "api", "engine", "datasets", "graph")
    }


@pytest.mark.parametrize("rule", ["reading-order", "file-selector"])
def test_a_record_run_without_a_rule_table_stops_before_any_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rule: str
) -> None:
    """The rule tables load from --package-dir when the run starts, so a
    broken one costs no live call."""
    for name in ("actions.json", "client-codes.json"):
        (tmp_path / name).write_bytes((capture.PACKAGE_DIR / name).read_bytes())
    (tmp_path / "rules").mkdir()
    for path in (capture.PACKAGE_DIR / "rules").glob("*.json"):
        if path.stem != rule:
            (tmp_path / "rules" / path.name).write_bytes(path.read_bytes())

    def transport(method: str, url: str, **kwargs: Any) -> Any:
        raise AssertionError(f"{method} {url} reached the network")

    monkeypatch.setattr(capture, "urllib_transport", transport)
    with pytest.raises(SystemExit, match=f"{rule}.json is missing"):
        capture.main(
            ["--package-dir", str(tmp_path), "record", "--only", "answer-declined"]
        )


def test_the_cloud_run_transport_sends_a_fresh_token_to_the_api_origin_alone() -> None:
    """The token reaches the API's origin and no signed storage URL, and the
    transport mints a new one once the held one has aged past its lifetime."""
    sent: list[tuple[str, str | None]] = []

    def transport(method: str, url: str, **kwargs: Any) -> Any:
        sent.append((url, kwargs["headers"].get("x-serverless-authorization")))
        return capture.Response(200, {}, b"")

    minted = iter(["t1", "t2"])
    now = [0.0]
    send = capture.cloud_run_transport(
        "https://api.example/api", transport, lambda: next(minted), lambda: now[0]
    )
    for url in (
        "https://api.example/api/search",
        "https://storage.googleapis.com/bucket/file?X-Goog-Signature=s",
        "https://api.example/api/datasets/files/x",
    ):
        send("GET", url, body=None, headers={}, timeout=1.0)
    now[0] = capture.ID_TOKEN_LIFETIME_S
    send("GET", "https://api.example/api/search", body=None, headers={}, timeout=1.0)
    assert [token for _, token in sent] == [
        "Bearer t1",
        None,
        "Bearer t1",
        "Bearer t2",
    ]


def _long_build_ctx(
    monkeypatch: pytest.MonkeyPatch,
    answers: Mapping[tuple[str, int], tuple[str, int | None]],
    built: set[str],
    starts: Mapping[str, int] | None = None,
) -> tuple[Any, list[str], list[str]]:
    """A context whose searches answer `answers`, (donors, year) to spec id
    and row estimate, and whose versions route lists a version of each spec
    in `built`, with the questions searched and the spec ids probed."""
    questions: list[str] = []
    probed: list[str] = []

    def search(self: Any, question: str) -> Any:
        questions.append(question)
        for (donors, year), (spec_id, rows) in answers.items():
            if question == capture.LONG_BUILD.format(donors=donors, year=year):
                spec = {
                    "spec_id": spec_id,
                    "definition": {"spec_id": spec_id},
                    "resolved": {"download": {"rows": rows}},
                }
                return capture.Answer({}, [{"spec": spec}], None, "definite")
        return capture.Answer({}, [], None, "declined")

    def newest(self: Any, spec_id: str) -> str | None:
        probed.append(spec_id)
        return "cv_built" if spec_id in built else None

    monkeypatch.setattr(capture.Session, "search", search)
    monkeypatch.setattr(capture.Session, "_newest", newest)
    ctx = capture.Context(
        capture.DEV_BASE_URL,
        capture._offline,
        ACTIONS,
        CLIENT_CODES,
        RULES,
        long_build_starts=starts or {},
    )
    return ctx, questions, probed


def test_a_long_build_takes_the_first_unbuilt_spec_in_the_band(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A year outside the row band, a built spec and a spec an earlier year
    answered are passed over, and each pick is searched for once."""
    in_band = capture.SYNC_ROWS + 1
    ctx, questions, probed = _long_build_ctx(
        monkeypatch,
        {
            ("DAC", 1960): ("spec_large", 2 * capture.SYNC_ROWS),
            ("DAC", 1961): ("spec_built", in_band),
            ("DAC", 1962): ("spec_built", in_band),
            ("DAC", 1963): ("spec_dac", in_band),
            ("OECD", 1960): ("spec_dac", in_band),
            ("OECD", 1961): ("spec_oecd", in_band),
        },
        {"spec_built"},
    )
    assert ctx.async_spec("DAC").spec_id == "spec_dac"
    assert ctx.async_spec("OECD").spec_id == "spec_oecd"
    assert ctx.async_spec("DAC").spec_id == "spec_dac"
    assert probed == ["spec_built", "spec_dac", "spec_oecd"]
    assert len(questions) == 6


def test_a_long_build_with_no_unbuilt_year_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(capture, "LONG_BUILD_YEARS", range(1960, 1962))
    in_band = capture.SYNC_ROWS + 1
    ctx, _, _ = _long_build_ctx(
        monkeypatch,
        {("DAC", 1960): ("spec_a", in_band), ("DAC", 1961): ("spec_b", in_band)},
        {"spec_a", "spec_b"},
    )
    with pytest.raises(capture.ShapeError, match="from 1960 to 1961"):
        ctx.async_spec("DAC")


def test_a_long_build_scan_stops_at_the_first_year_within_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later start year estimates fewer rows, so none after it can be in
    the band, and the scan stops without searching them."""
    ctx, questions, _ = _long_build_ctx(
        monkeypatch,
        {
            ("DAC", 1960): ("spec_a", capture.SYNC_ROWS),
            ("DAC", 1961): ("spec_b", capture.SYNC_ROWS + 1),
        },
        set(),
    )
    with pytest.raises(capture.ShapeError, match="no long build left: from 1960"):
        ctx.async_spec("DAC")
    assert len(questions) == 1


def test_a_long_build_scan_starts_after_the_recorded_year(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_band = capture.SYNC_ROWS + 1
    ctx, questions, _ = _long_build_ctx(
        monkeypatch,
        {("DAC", 1960): ("spec_a", in_band), ("DAC", 1968): ("spec_b", in_band)},
        set(),
        starts={"DAC": 1968},
    )
    assert ctx.async_spec("DAC").spec_id == "spec_b"
    assert questions == [capture.LONG_BUILD.format(donors="DAC", year=1968)]


def test_the_long_build_scans_start_after_the_recorded_picks() -> None:
    """Each donor group's scan starts the year after its record's pick, so a
    re-record moves the start with the pick."""
    recorded = {
        donors: capture.recorded_start_year(
            json.loads((SCENARIOS / f"{name}.json").read_text(encoding="utf-8"))
        )
        for donors, name in capture.LONG_BUILD_RECORDS.items()
    }
    assert set(recorded) == {"DAC", "OECD"}
    assert all(isinstance(year, int) for year in recorded.values())
    assert capture.long_build_starts(SCENARIOS) == {
        donors: year + 1 for donors, year in recorded.items()
    }


def test_a_long_build_scan_skips_a_year_without_an_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx, _, _ = _long_build_ctx(
        monkeypatch,
        {
            ("DAC", 1960): ("spec_a", None),
            ("DAC", 1961): ("spec_b", capture.SYNC_ROWS + 1),
        },
        set(),
    )
    assert ctx.async_spec("DAC").spec_id == "spec_b"


def test_the_running_operation_keeps_party_totals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The operation another process starts posts the plain rendering, which
    the recorded resume and result read."""
    ctx, _, _ = _long_build_ctx(
        monkeypatch, {("OECD", 1960): ("spec_oecd", capture.SYNC_ROWS + 1)}, set()
    )
    minted: list[dict[str, Any]] = []

    def mint(self: Any, spec: Any, **options: Any) -> str:
        minted.append(options)
        return "op_x"

    monkeypatch.setattr(capture.Session, "mint", mint)
    assert ctx.running_operation() == "op_x"
    assert minted == [{"party_totals": True}]


def _pending_session(
    pendings: int, retry_after: str
) -> tuple[capture.Session, capture.Served, dict[str, Any], list[float]]:
    """A session over `analysis-summed-root` with `pendings` 202s answered
    before its 200, each with `retry_after`."""
    record = _load("analysis-summed-root")
    posted = record["exchanges"][0]
    pending = {
        "request": copy.deepcopy(posted["request"]),
        "response": {
            "status": 202,
            "headers": {
                "content-type": "application/json",
                "x-dfo-trace-id": "6" * 32,
                "retry-after": retry_after,
            },
            "json": {"status": "pending", "retry_after_s": 0.25, "operations": []},
        },
    }
    record["exchanges"][:0] = [copy.deepcopy(pending) for _ in range(pendings)]
    served = capture.Served(record, SCENARIOS)
    recorder = capture.Recorder(record["name"], served.base_url, served)
    slept: list[float] = []
    session = capture.Session(
        recorder, ACTIONS, CLIENT_CODES, RULES, read_shape=_shape, sleep=slept.append
    )
    return session, served, record, slept


def test_a_pending_analysis_sleeps_its_wait_and_posts_the_same_body_again() -> None:
    session, served, record, slept = _pending_session(1, "3")
    capture.drive(session, record["call"])
    assert served.pending == []
    assert slept == [3.0]
    (outcome,) = session.expect
    assert outcome["analysis"]["pending_waits"] == [3.0]
    assert {**outcome["analysis"], "pending_waits": None} == {
        **record["expect"][0]["analysis"],
        "pending_waits": None,
    }


def test_a_pending_analysis_fails_the_recording_past_the_wait_budget() -> None:
    session, _, record, slept = _pending_session(11, "60")
    with pytest.raises(capture.ShapeError, match="660 s of waits"):
        capture.drive(session, record["call"])
    assert sum(slept) == 600.0


def test_each_embedded_manifest_is_a_served_derived_manifest() -> None:
    """The derived manifest a synthetic answer embeds validates against the
    served `DerivedManifest`, as the derived manifest route answers it."""
    openapi = json.loads((capture.PACKAGE_DIR / "served" / "openapi.json").read_text())
    routes = sys.modules["validate_client_contract"]._Routes(openapi)
    embedded = [
        exchange["response"]["json"]["manifest"]
        for exchange in _load("analysis-stored-manifest")["exchanges"]
        if "manifest" in exchange["response"].get("json", {})
    ]
    assert embedded
    for manifest in embedded:
        assert routes.validate("/components/schemas/DerivedManifest", manifest) == []
