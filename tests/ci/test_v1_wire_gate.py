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
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Literal
from unittest.mock import patch

import httpx
import httpx2
import pytest

from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphReadError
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


TIMING = {"pattern": "/replay/search/*/*/body/diagnostics/timing_ms/total", "shape": r"\d+"}


@pytest.mark.parametrize(
    ("head_timing", "masked"),
    [({"total": 9}, True), ({}, False), ({"total": "9"}, False), ({"total": 9.5}, False)],
    ids=["value-differs", "member-missing", "kind-differs", "shape-differs"],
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
    assert gate.mask_failures(masks) == []
    assert gate.negative_control([e["pointer"] for e in masks["exact"]], masks["value_only"]) == []


def test_a_value_only_mask_without_a_shape_is_refused() -> None:
    masks = {"exact": [], "value_only": [{"pattern": "/a", "why": "w"}]}
    assert gate.mask_failures(masks) == ["value-only mask /a has no valid shape"]


def test_a_share_url_moving_under_v2_fails_through_its_masks_shape() -> None:
    masks = json.loads((gate.DATA / "masks.json").read_text(encoding="utf-8"))
    row = "/replay/presentation/share-create-search"

    def dump(url: str, embed: str) -> dict:
        body = {"id": "MoQzpyPH", "url": url, "embed_url": embed}
        return {"replay": {"presentation": {"share-create-search": [{"body": body}]}}}

    base = dump("https://site.example/s/MoQzpyPH", "https://site.example/embed/MoQzpyPH")
    moved = dump("https://site.example/v2/s/g7fZAC9f", "https://site.example/v2/embed/g7fZAC9f")
    other_id = dump("https://site.example/s/g7fZAC9f", "https://site.example/embed/g7fZAC9f")
    judged = {
        name: gate.judge(base, head, masks=[], allowed={}, value_only=masks["value_only"])[0]
        for name, head in (("moved", moved), ("other_id", other_id))
    }
    assert judged["other_id"] == []
    assert {line.split("\n")[0] for line in judged["moved"]} == {
        f"difference at {row}/0/body/url",
        f"difference at {row}/0/body/embed_url",
    }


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


@pytest.mark.parametrize(
    ("status", "pointer", "entry_base", "fails"),
    [
        (200, "/probe/a/0/status", 404, False),
        (404, "/probe/a/0/status", 404, False),
        (410, "/probe/a/0/status", 404, True),
        (200, "/probe/b/0/status", 404, True),
        (200, "/probe/a/1/status", 404, True),
        (200, "/probe/a/0/status", 410, True),
        (404, "/probe/a/0/status", 410, False),
    ],
    ids=[
        "landed",
        "not-landed",
        "neither-status",
        "other-request",
        "other-answer",
        "entry-base-not-recorded",
        "entry-base-not-recorded-base-meets-expect",
    ],
)
def test_the_base_may_answer_the_status_a_strict_entry_changed(
    status: int, pointer: str, entry_base: int, fails: bool
) -> None:
    corpus = {"probe": [{"id": "a", "expect": [404]}], "replay": {}}
    strict = [{"pointer": pointer, "base": entry_base, "head": 200, "why": "w"}]
    assert bool(gate.check_base(dump_answering(status), corpus, strict)) is fails


def test_a_landed_status_in_a_replay_leg_names_its_leg() -> None:
    row = dump_answering(200)["probe"][0]
    dump = {"probe": [], "replay": {"search": [row]}}
    corpus = {"probe": [], "replay": {"search": [{"id": "a", "expect": [404]}]}}
    entry = {"pointer": "/replay/search/a/0/status", "base": 404, "head": 200, "why": "w"}
    assert gate.check_base(dump, corpus, [entry]) == []
    assert gate.check_base(dump, corpus, [entry | {"pointer": "/probe/a/0/status"}])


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


def observed(request: httpx.Request | httpx2.Request) -> dict:
    """The mixer's answer to an observation read. `v0` has no data anywhere."""
    if request.method == "GET":
        asked = httpx.QueryParams(request.url.query)
        variables, entities = asked.get_list("variable.dcids"), asked.get_list("entity.dcids")
    else:
        body = json.loads(request.content)
        variables, entities = body["variable"]["dcids"], body["entity"]["dcids"]
    held = [variable for variable in variables if variable != "v0"]
    return {
        "byVariable": {"v0": {}}
        | {
            variable: {
                "byEntity": {
                    entity: {"orderedFacets": [{"facetId": f"f-{variable}", "obsCount": 2}]}
                    for entity in entities
                }
            }
            for variable in held
        },
        "facets": {
            f"f-{variable}": {"importName": variable, "unit": f"unit-{variable}"}
            for variable in held
        },
    }


@pytest.mark.parametrize("url_budget", [None, 4000], ids=["post", "get"])
def test_parallel_facet_reads_replay_however_the_cache_splits_them(
    tmp_path: Path, url_budget: int | None
) -> None:
    """Two reads sharing variables, once one after the other and once with the second
    checking the facet cache before the first has landed, send different requests, read the
    same facets, and replay from one recording. A pair no request recorded still misses."""
    path = tmp_path / "leg.json.gz"
    first, second = ["v0", "v1", "v2"], ["v0", "v2", "v3"]
    sent: list[list[str]] = []
    first_sent, second_sent = threading.Event(), threading.Event()

    def client() -> GraphClient:
        return GraphClient(
            base_url=f"{transport.OFFLINE_GRAPH}/core/api",
            obs_cache_size=100,
            observation_get_url_budget_bytes=url_budget,
        )

    def variables_of(request: httpx.Request) -> list[str]:
        read = transport.facet_read(request.method, str(request.url), request.content)
        assert read is not None
        return read[1]

    def live(_transport: object, request: httpx.Request) -> httpx.Response:
        sent.append(variables_of(request))
        library = transport.library_of(request)
        return library.Response(200, json=observed(request), request=request)

    with (
        patch.object(httpx.HTTPTransport, "handle_request", live),
        patch.object(httpx2.HTTPTransport, "handle_request", live),
        transport.exchanges(path, mode="record") as seen,
    ):
        graph = client()
        in_turn = [graph.observation_facets_batch(asked, ["e1"]) for asked in (first, second)]
    transport.save(seen, path, commits=["c0ffee"], day="2026-12-18")
    assert sent == [["v0", "v1", "v2"], ["v3"]]

    replayed: list[list[str]] = []
    answer = transport.Exchanges.answer

    def held_until_both_are_sent(self: transport.Exchanges, request: httpx.Request) -> object:
        replayed.append(variables_of(request))
        (second_sent if first_sent.is_set() else first_sent).set()
        assert second_sent.wait(10)
        return answer(self, request)

    transport.READS.clear()
    with (
        patch.object(transport.Exchanges, "answer", held_until_both_are_sent),
        transport.exchanges(path, mode="replay") as replay,
        ThreadPoolExecutor(2) as pool,
    ):
        graph = client()
        one = pool.submit(graph.observation_facets_batch, first, ["e1"])
        assert first_sent.wait(10)
        two = pool.submit(graph.observation_facets_batch, second, ["e1"])
        at_once = [one.result(), two.result()]
    assert replayed == [first, second]
    assert replay.misses == []
    assert at_once == in_turn
    assert at_once[1]["v3"]["e1"][0].unit == "unit-v3"
    assert sorted(item[-2:] for item in transport.READS) == ["v0", "v1", "v2", "v3"]

    with transport.exchanges(path, mode="replay") as replay:
        for variables, entity in ((["v1", "v4"], "e1"), (["v1"], "e2")):
            with pytest.raises(GraphReadError):
                client().observation_facets_batch(variables, [entity])
    assert len(set(replay.misses)) == 2


FACETS = ("variable", "entity", "facet")


def observation(*variables: str, select: tuple[str, ...] = FACETS, **more: object) -> httpx.Request:
    body = {"select": select, "variable": {"dcids": variables}, "entity": {"dcids": ["e"]}} | more
    return httpx.Request(
        "POST", f"{transport.OFFLINE_GRAPH}/core/api/v2/observation", content=json.dumps(body)
    )


def facet_answer(unit: str, *variables: str, **more: object) -> dict:
    entry = {"byEntity": {"e": {"orderedFacets": [{"facetId": "f"}]}}}
    return {"byVariable": dict.fromkeys(variables, entry), "facets": {"f": {"unit": unit}}} | more


def test_a_regrouped_facet_answer_has_the_shape_the_graph_sends() -> None:
    seen = transport.Exchanges(mode="record")
    recorded_answer = facet_answer("u", "v1") | {
        "byVariable": facet_answer("u", "v1")["byVariable"] | {"none": {}}
    }
    seen.keep(observation("v1", "none"), httpx.Response(200, json=recorded_answer))
    assert seen.lookup(observation("none", "v1")).json() == recorded_answer
    assert seen.lookup(observation("none")).json() == {"byVariable": {"none": {}}}


@pytest.mark.parametrize(
    ("second", "answer", "asked", "named"),
    [
        (
            observation("v1", "v2"),
            facet_answer("other", "v1", "v2"),
            observation("v2", "v1"),
            "v1 at e",
        ),
        (observation("v2"), facet_answer("other", "v2"), observation("v1", "v2"), None),
        (
            observation("v2"),
            facet_answer("u", "v2", nextToken="n"),
            observation("v1", "v2"),
            "v2 at e",
        ),
    ],
    ids=["one-pair-two-answers", "one-facet-id-two-facets", "paged"],
)
def test_a_facet_answer_is_not_built_from_recordings_that_disagree_or_stop_short(
    second: httpx.Request, answer: dict, asked: httpx.Request, named: str | None
) -> None:
    seen = transport.Exchanges(mode="record")
    seen.keep(observation("v1"), httpx.Response(200, json=facet_answer("u", "v1")))
    seen.keep(second, httpx.Response(200, json=answer))
    assert seen.lookup(second).json() == answer
    with pytest.raises(transport.ExchangeMiss):
        seen.answer(asked)
    [miss] = seen.misses
    assert (f"recorded answers for {named} differ" in miss) is (named is not None)


@pytest.mark.parametrize(
    "more",
    [
        {"select": (*FACETS, "date", "value")},
        {"date": "LATEST"},
        {"date": ""},
        {"filter": {"domains": ["example.org"]}},
    ],
    ids=["dated-select", "date", "empty-date", "filter"],
)
def test_any_other_observation_read_replays_on_its_exact_body(more: dict) -> None:
    seen = transport.Exchanges(mode="record")
    asked = observation("v1", "v2", **more)
    seen.keep(asked, httpx.Response(200, json=facet_answer("u", "v1", "v2")))
    assert seen.lookup(asked) is not None
    assert seen.lookup(observation("v2", "v1", **more)) is None


def test_a_variable_added_to_a_facet_read_replays_and_shows_in_the_comparison(
    tmp_path: Path,
) -> None:
    path = tmp_path / "leg.json.gz"
    seen = transport.Exchanges(mode="record")
    seen.keep(observation("v1", "v2"), httpx.Response(200, json=facet_answer("u", "v1", "v2")))
    transport.save(seen, path, commits=["c0ffee"], day="2026-12-18")

    def leg(*reads: tuple[str, ...]) -> dict:
        transport.READS.clear()
        with transport.exchanges(path, mode="replay"), httpx.Client() as client:
            for variables in reads:
                client.send(observation(*variables))
        return {"reads": {"search": dict(transport.READS)}}

    base = leg(("v1",))
    assert gate.judge(base, leg(("v1",), ("v1",)), masks=[], allowed={})[0] == []
    failures, _ = gate.judge(base, leg(("v2", "v1")), masks=[], allowed={})
    assert len(failures) == 1
    assert "v2" in failures[0].split("\n")[0]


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


@pytest.mark.parametrize(
    ("entry", "dump", "step"),
    [
        (STRICT, leaf_dump(2), "Remove this entry."),
        (
            {"pointer": "/probe/a/0/status", "base": 404, "head": 200, "why": "w"},
            {"probe": {"a": [{"status": 200}]}},
            "Remove this entry and set answer 0 of the expect of corpus row probe/a to 200.",
        ),
        (
            {"pointer": "/replay/search/a/1/status", "base": 404, "head": 200, "why": "w"},
            {"replay": {"search": {"a": [{"status": 200}, {"status": 200}]}}},
            "Remove this entry and set answer 1 of the expect of corpus row search/a to 200.",
        ),
    ],
    ids=["value", "probe-status", "replay-status"],
)
def test_a_strict_entry_whose_head_value_the_base_holds_has_landed(
    entry: dict, dump: dict, step: str
) -> None:
    failures, notes = gate.judge(dump, dump, masks=[], allowed={"strict": [entry]})
    assert failures == []
    assert [note for note in notes if note.startswith("::warning")] == [
        f"::warning title=v1 wire gate landed entry::strict entry {entry['pointer']} "
        f"has landed: the base holds its head value. {step}"
    ]


def test_a_strict_entry_matching_nothing_while_the_base_holds_its_base_value_is_stale() -> None:
    failures, _ = gate.judge(leaf_dump(1), leaf_dump(1), masks=[], allowed={"strict": [STRICT]})
    assert failures == [
        "stale strict entry /probe/a/0/body/value: matches nothing, and the base still "
        "holds its recorded base value"
    ]


def test_a_landed_entry_allows_no_other_change() -> None:
    failures, _ = gate.judge(leaf_dump(2), leaf_dump(1), masks=[], allowed={"strict": [STRICT]})
    assert failures and failures[0].startswith("difference at /probe/a/0/body/value")


def routes_dump(*routes: tuple[list[str], str, bool], answers: list[dict]) -> dict:
    return {
        "static": {
            "deployed": {
                "routes": [
                    {"methods": methods, "path": path, "include_in_schema": shown}
                    for methods, path, shown in routes
                ]
            }
        },
        "probe": [{"id": "p", "answers": answers}],
        "replay": {},
    }


ROUTES = (
    (["GET", "HEAD"], "/api/x/operations/{op}", True),
    (["GET"], "/api/x/{id}/{version}", True),
    (["POST"], "/api/y", True),
    (["POST"], "/api/hidden", False),
    (sorted(gate.EVERY_METHOD), "/api/x/{id:malformed}", False),
    (["GET"], "/v2/z", True),
)


def test_only_a_2xx_answer_from_the_operations_own_route_covers_it() -> None:
    answers = [
        {"status": 404, "route": "GET /api/x/operations/{op}"},
        {"status": 201, "route": "POST /api/y"},
        {"status": 200, "route": "GET /api/x/{id}/{version}"},
        {"status": 200, "route": "POST /api/hidden"},
        {"status": 400, "route": "PATCH /api/x/{id:malformed}"},
        {"status": 200, "route": None},
        {"status": 405, "route": "DELETE /api/y"},
    ]
    dump = routes_dump(*ROUTES, answers=answers)
    nothing = {"why": "w", "reached_by": "nothing"}
    misses = {"why": "w", "reached_by": "misses"}
    explained = {"GET /api/x/operations/{op}": misses, "* /api/x/{id:malformed}": misses}
    assert gate.coverage_failures(dump, {}) == [
        "v1 operation * /api/x/{id:malformed} is reached only by a miss and has no reason",
        "v1 operation GET /api/x/operations/{op} is reached only by a miss and has no reason",
    ]
    assert gate.coverage_failures(dump, explained) == []
    assert gate.coverage_failures(dump, {**explained, "GET /api/x/operations/{op}": nothing}) == [
        "uncovered.json says nothing reaches GET /api/x/operations/{op}, but a miss does"
    ]
    hidden_unanswered = routes_dump(*ROUTES, answers=[a for a in answers if "hidden" not in str(a)])
    assert gate.coverage_failures(hidden_unanswered, explained) == [
        "v1 operation POST /api/hidden has no corpus request and no reason"
    ]
    assert gate.coverage_failures(dump, {**explained, "POST /api/y": nothing}) == [
        "uncovered.json lists POST /api/y, which the corpus covers"
    ]
    assert gate.coverage_failures(dump, {**explained, "GET /api/gone": nothing}) == [
        "uncovered.json lists GET /api/gone, which the base does not serve"
    ]
    stray = routes_dump(*ROUTES, answers=[*answers, {"status": 200, "route": "GET /api/q"}])
    assert gate.coverage_failures(stray, explained) == [
        "an answer names route GET /api/q, which the table lacks"
    ]


def test_each_answer_names_the_route_that_answered_it(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import APIRouter, FastAPI, routing
    from fastapi.testclient import TestClient

    from scripts import v1_wire_gate_probe as probe

    monkeypatch.setattr(routing, "_route_selected", routing._route_selected)
    probe.track_routes()
    inner = APIRouter()
    inner.add_api_route("/x/{a:int}", lambda a: {}, methods=["GET"])
    app = FastAPI()
    app.include_router(inner, prefix="/api")
    client = TestClient(app)
    assert probe.answer(client, {"method": "GET", "path": "/api/x/1"})["route"] == (
        "GET /api/x/{a:int}"
    )
    assert probe.answer(client, {"method": "GET", "path": "/nope"})["route"] is None


def test_the_committed_uncovered_entries_give_a_reason() -> None:
    uncovered = json.loads((gate.DATA / "uncovered.json").read_text(encoding="utf-8"))
    assert all(
        entry["why"].strip() and entry["reached_by"] in ("nothing", "misses")
        for entry in uncovered["operations"].values()
    )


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
    assert any(line.startswith(f"allowance added: mask value-only {removed} = ") for line in lines)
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


@pytest.mark.parametrize(
    ("body", "shown"),
    [(b"unrecorded", "unrecorded |"), (b"x" * 3000, "x" * 400 + " (2600 characters cut) |")],
    ids=["short", "long"],
)
def test_a_miss_the_app_swallows_still_fails_the_leg(
    tmp_path: Path, body: bytes, shown: str
) -> None:
    path = transport.recording_path(tmp_path, "leg")
    transport.save(recorded(NODE_URL, b"{}"), path, commits=["c0ffee"], day="2026-12-18")
    # The miss surfaces on leaving the recording, after the app absorbed the read failure.
    with (
        pytest.raises(transport.ExchangeMiss, match="replay missed") as missed,
        transport.leg_recording(tmp_path, "leg", recording=False),
        contextlib.suppress(httpx.TransportError),
    ):
        httpx.post(NODE_URL, content=body)
    assert f"replay missed POST {NODE_URL} {shown}" in str(missed.value)


SUBCLASSES = {"Thing": ["A", "B"], "A": ["A1", "A2"], "B": ["B1"], "A1": [], "A2": [], "B1": []}


def listing(*nodes: str) -> bytes:
    return json.dumps({"nodes": list(nodes), "property": "<-subClassOf"}).encode()


def subclass_graph(paged: str | None = None, failing: str | None = None):
    """A graph answering `<-subClassOf` listings from `SUBCLASSES`, paging a listing that
    names `paged` and failing one that names `failing`."""

    def sent(_transport: object, request: httpx.Request) -> httpx.Response:
        nodes = json.loads(request.content)["nodes"]
        if failing in nodes:
            return httpx.Response(503, json={"error": "busy"}, request=request)
        data = {
            node: {"arcs": {"subClassOf": {"nodes": [{"dcid": s} for s in SUBCLASSES[node]]}}}
            if SUBCLASSES[node]
            else {}
            for node in nodes
        }
        answer = {"data": data} | ({"nextToken": "n1"} if paged in nodes else {})
        return httpx.Response(200, json=answer, request=request)

    return sent


def test_record_lists_every_subclass_so_any_grouping_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("V1_WIRE_GATE_RECORD_GRAPH_BASE", raising=False)
    with (
        patch.object(httpx.HTTPTransport, "handle_request", subclass_graph()),
        transport.leg_recording(tmp_path, "leg", recording=True),
    ):
        # The leg itself lists only the root.
        httpx.post(NODE_URL, content=listing("Thing"))

    with transport.leg_recording(tmp_path, "leg", recording=False):
        regrouped = httpx.post(NODE_URL, content=listing("B1", "A", "Thing"))
    assert regrouped.json()["data"] == {
        "B1": {},
        "A": {"arcs": {"subClassOf": {"nodes": [{"dcid": "A1"}, {"dcid": "A2"}]}}},
        "Thing": {"arcs": {"subClassOf": {"nodes": [{"dcid": "A"}, {"dcid": "B"}]}}},
    }
    # A class outside every recorded closure misses, and the miss fails the leg.
    with (
        pytest.raises(transport.ExchangeMiss, match='"Outside"'),
        transport.leg_recording(tmp_path, "leg", recording=False),
        contextlib.suppress(httpx.TransportError),
    ):
        httpx.post(NODE_URL, content=listing("A", "Outside"))


@pytest.mark.parametrize(
    ("graph", "reason"),
    [(subclass_graph(paged="A"), "is paged"), (subclass_graph(failing="B1"), "answered 503")],
    ids=["paged", "errored"],
)
def test_record_refuses_a_subclass_closure_it_cannot_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, graph: object, reason: str
) -> None:
    monkeypatch.delenv("V1_WIRE_GATE_RECORD_GRAPH_BASE", raising=False)
    with (
        pytest.raises(transport.RecordingIncomplete, match=reason),
        patch.object(httpx.HTTPTransport, "handle_request", graph),
        transport.leg_recording(tmp_path, "leg", recording=True),
    ):
        httpx.post(NODE_URL, content=listing("Thing"))
    assert not transport.recording_path(tmp_path, "leg").exists()


def test_a_recorded_listing_leaving_out_a_class_is_incomplete() -> None:
    rows = recorded(NODE_URL, b'{"data": {"A": {}}}', listing("A", "B")).stored.values()
    with pytest.raises(transport.RecordingIncomplete, match="leaves out B"):
        transport.subclass_closures(rows)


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


def test_a_fetch_step_answers_the_digest_of_each_zip_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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

        def get(self, path: str, *, follow_redirects: bool) -> httpx.Response:
            assert (path, follow_redirects) == ("/files/z", False)
            signed = "http://127.0.0.1:4443/bucket/z?X-Goog-Signature=abc"
            return httpx.Response(302, headers={"location": signed})

    class Stored(io.BytesIO):
        status, headers = 200, {"content-type": "application/zip"}

    def stored(url: str, **_: object) -> Stored:
        assert url == "http://127.0.0.1:4443/bucket/z?X-Goog-Signature=abc"
        return Stored(zipped)

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", stored)

    rows = probe.answer_all(
        Client(), [{"id": "m", "method": "POST", "path": "/m", "then": [{"fetch": "{/body/url}"}]}]
    )
    fetched = rows[0]["answers"][1]
    assert fetched["status"] == 200
    assert fetched["redirect"] == "http://127.0.0.1:4443/bucket/z"
    assert fetched["sha256"] == hashlib.sha256(zipped).hexdigest()
    assert fetched["members"] == {"data.csv": hashlib.sha256(b"a,b\n1,2\n").hexdigest()}


def test_a_tree_holding_a_dotenv_is_refused(tmp_path: Path) -> None:
    python = tmp_path / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    python.chmod(0o755)
    (tmp_path / ".env").write_text("DFO_V2_IDENTITY=1\n", encoding="utf-8")
    with pytest.raises(gate.GateError, match=r"\.env"):
        gate.run_probe(tmp_path, {}, tmp_path, "dump")


def static_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, built: object, legs: Sequence[str] = ()
) -> dict:
    from fastapi import FastAPI

    from scripts import v1_wire_gate_probe as probe

    def deployed() -> FastAPI:
        built()
        return FastAPI()

    monkeypatch.setattr(probe, "bound_inputs", lambda _release: contextlib.nullcontext())
    monkeypatch.setattr(probe, "deployed_app", deployed)
    monkeypatch.setattr(probe, "worker_app", FastAPI)
    monkeypatch.setattr(probe, "code_registries", dict)
    monkeypatch.setattr(probe, "settings_models", dict)
    monkeypatch.setattr(probe, "corpus_rows", lambda *_: [])
    monkeypatch.setattr(probe, "leg_names", lambda _data: list(legs))
    for flag in probe.V1_SURFACE_FLAGS:
        monkeypatch.setenv(f"DFO_{flag}_SURFACE", "0")
    out = tmp_path / "dump.json"
    probe.dump(tmp_path, tmp_path, tmp_path, out)
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["DFO_V2_IDENTITY", "DFO_ADMISSION"])
def test_a_v2_setting_the_app_loads_while_it_builds_stops_the_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match=name):
        static_dump(tmp_path, monkeypatch, lambda: os.environ.__setitem__(name, "1"))
    os.environ.pop(name, None)


def test_a_connection_refused_while_the_deployed_app_builds_fails_the_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import v1_wire_gate_probe as probe

    monkeypatch.setattr(probe, "REFUSED", probe.REFUSED)
    probe.REFUSED.clear()
    dumped = static_dump(tmp_path, monkeypatch, lambda: probe.REFUSED.append("203.0.113.9"))
    assert "203.0.113.9" in dumped["leg_errors"]["static-and-probes"]
    probe.REFUSED.clear()


def test_a_connection_refused_while_an_openapi_document_builds_fails_the_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import FastAPI

    from scripts import v1_wire_gate_probe as probe

    def refused(_app: FastAPI) -> dict:
        probe.REFUSED.append("203.0.113.9")
        return {}

    monkeypatch.setattr(FastAPI, "openapi", refused)
    dumped = static_dump(tmp_path, monkeypatch, lambda: None)
    assert "203.0.113.9" in dumped["leg_errors"]["openapi"]
    assert "static-and-probes" not in dumped["leg_errors"]
    probe.REFUSED.clear()


def test_the_dump_answers_every_leg_before_it_builds_an_openapi_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import FastAPI

    from scripts import v1_wire_gate_probe as probe

    steps: list[str] = []

    def documented(app: FastAPI) -> dict:
        steps.append("openapi")
        return {"title": app.title}

    def leg(_data: Path, _work: Path, name: str, *, recording: bool) -> list:
        steps.append(name)
        probe.LEG_READS[name] = {}
        return []

    monkeypatch.setattr(FastAPI, "openapi", documented)
    monkeypatch.setattr(probe, "replay_leg", leg)
    dumped = static_dump(tmp_path, monkeypatch, lambda: None, legs=["graph", "search"])
    assert steps == ["graph", "search", "openapi", "openapi"]
    for app in ("deployed", "worker"):
        assert dumped["static"][app]["openapi"] == {"title": "FastAPI"}


def test_settings_values_redact_secrets_by_type_and_name_at_any_depth() -> None:
    from pydantic import BaseModel, SecretStr
    from pydantic_settings import BaseSettings

    from scripts import v1_wire_gate_probe as probe

    class Site(BaseModel):
        signing: SecretStr = SecretStr("s3cr3t-sign")
        upstream: str = "https://user:p4ss@host.example/x"
        public: str = "https://host.example/x"

    class Model(BaseSettings):
        api_key: str = "k3y-value"
        first_party_principal: str = "svc@project.iam"
        caller_hmac: str = "hm4c-value"
        store_dsn: str = "postgresql://u:pw@db/x"
        site: Site = Site()
        accounts: dict[str, str] = {"token": "t0ken-value", "label": "kept"}
        timeout_s: float = 2.5
        principal_source: Literal["secret", "account"] = "secret"

    values = probe.settings_values(Model())
    text = json.dumps(values)
    for secret in (
        "k3y-value",
        "svc@project.iam",
        "hm4c-value",
        "pw@db",
        "s3cr3t",
        "p4ss",
        "t0ken",
    ):
        assert secret not in text
    assert values["timeout_s"] == 2.5
    assert values["principal_source"] == "secret"
    assert values["site"]["public"] == "https://host.example/x"
    assert values["accounts"]["label"] == "kept"


def test_input_changes_report_env_uncovered_rows_tests_and_edited_reasons(tmp_path: Path) -> None:
    import shutil

    head = gate.DATA.parent.parent
    base = tmp_path / "base"
    shutil.copytree(gate.DATA, base / "scripts" / "v1_wire_gate_data")
    for name in ("v1_wire_gate.py", "v1_wire_gate_probe.py"):
        shutil.copy(head / "scripts" / name, base / "scripts" / name)
    shutil.copytree(head / "scripts" / "v1_wire_gate_legs", base / "scripts" / "v1_wire_gate_legs")
    (base / "tests" / "ci").mkdir(parents=True)
    (base / "tests" / "ci" / "test_v1_wire_gate.py").write_text("# older\n", encoding="utf-8")
    data = base / "scripts" / "v1_wire_gate_data"
    (data / "env").write_text("TZ=UTC\n", encoding="utf-8")
    uncovered = json.loads((data / "uncovered.json").read_text(encoding="utf-8"))
    dropped = sorted(uncovered["operations"])[0]
    del uncovered["operations"][dropped]
    (data / "uncovered.json").write_text(json.dumps(uncovered), encoding="utf-8")
    corpus = json.loads((data / "corpus" / "datasets.json").read_text(encoding="utf-8"))
    corpus[0]["path"] += "?changed"
    (data / "corpus" / "datasets.json").write_text(json.dumps(corpus), encoding="utf-8")
    differences = json.loads((data / "differences.json").read_text(encoding="utf-8"))
    differences["strict"][0]["why"] = "an older reason"
    gone = {"pointer": "/probe/gone", "base": 1, "head": 2, "why": "w"}
    differences["strict"].append(gone)
    (data / "differences.json").write_text(json.dumps(differences), encoding="utf-8")
    lines = gate.input_changes(base, head)
    assert "environment file changed" in lines
    assert any(line.startswith(f"allowance added: uncovered {dropped} = ") for line in lines)
    assert f"corpus row changed: datasets/{corpus[0]['id']}" in lines
    assert "gate tests changed: tests/ci/test_v1_wire_gate.py" in lines
    edited = f"allowance changed: strict {differences['strict'][0]['pointer']}: "
    assert any(line.startswith(edited) and "an older reason" in line for line in lines)
    assert f"allowance removed: strict /probe/gone = {json.dumps(gone, sort_keys=True)}" in lines
    assert not any(line.startswith("allowance added: strict") for line in lines)
    listed = data / "uncovered.json"
    assert gate.ratchet_failures(base) == [
        f"uncovered.json adds {dropped}, which {listed} does not hold"
    ]
    target = tmp_path / "target-uncovered.json"
    listed.rename(target)
    assert gate.ratchet_failures(base) == []
    assert gate.ratchet_failures(base, target) == [
        f"uncovered.json adds {dropped}, which {target} does not hold"
    ]


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (None, "does not exist"),
        ("", "is not JSON"),
        ("{not json", "is not JSON"),
        ("{}", "holds no operations object"),
        ('{"operations": []}', "holds no operations object"),
    ],
    ids=["missing", "empty", "invalid", "no-operations", "operations-list"],
)
def test_a_bad_ratchet_list_fails_before_the_legs_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str | None, reason: str
) -> None:
    listed = tmp_path / "target-uncovered.json"
    if content is not None:
        listed.write_text(content, encoding="utf-8")
    with patch.object(gate, "run_probe", side_effect=AssertionError("a leg ran")):
        exit_code = gate.main([str(tmp_path), str(tmp_path), f"--ratchet-list={listed}"])
    assert exit_code == 1
    assert capsys.readouterr().out == f"FAIL --ratchet-list {listed} {reason}\n"


def test_a_ratchet_list_with_operations_is_accepted(tmp_path: Path) -> None:
    listed = tmp_path / "target-uncovered.json"
    listed.write_text('{"operations": {}}', encoding="utf-8")
    assert gate.ratchet_list_error(listed) is None


def test_a_settings_model_only_the_head_has_fails_unless_named() -> None:
    def dump(models: dict) -> dict:
        return {"static": {"settings": models}}

    base, head = dump({}), dump({"pkg.NewSettings": {"enabled": True}})
    failures, _ = gate.judge(base, head, masks=[], allowed={})
    assert failures and failures[0].startswith("difference at /static/settings/pkg.NewSettings")
    entry = {
        "pointer": "/static/settings/pkg.NewSettings",
        "base": gate.ABSENT,
        "head": {"enabled": True},
        "why": "w",
    }
    assert gate.judge(base, head, masks=[], allowed={"strict": [entry]})[0] == []
    assert gate.new_settings_models(base, head) == [
        'settings model new in the head: pkg.NewSettings = {"enabled": true}'
    ]


def test_a_push_compares_with_dev_and_a_push_to_dev_with_its_old_tip(
    tmp_path: Path,
) -> None:
    import yaml

    workflow = yaml.safe_load((gate.DATA.parents[1] / ".github/workflows/ci.yml").read_text())
    (script,) = [
        step["run"]
        for step in workflow["jobs"]["v1-wire-gate"]["steps"]
        if step.get("name") == "Compute the base commit"
    ]

    def git(*args: str, cwd: Path) -> str:
        done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    origin, head = tmp_path / "origin", tmp_path / "head"
    git("init", "-q", "-b", "dev", str(origin), cwd=tmp_path)
    for name in ("user.name", "user.email"):
        git("config", name, "gate", cwd=origin)
    (origin / "a").write_text("a", encoding="utf-8")
    git("add", "a", cwd=origin)
    git("commit", "-qm", "a", cwd=origin)
    dev = git("rev-parse", "HEAD", cwd=origin)
    git("clone", "-q", str(origin), str(head), cwd=tmp_path)
    for name in ("user.name", "user.email"):
        git("config", name, "gate", cwd=head)
    git("checkout", "-qb", "feature", cwd=head)
    git("commit", "-q", "--allow-empty", "-m", "rewritten", cwd=head)
    rewritten = git("rev-parse", "HEAD", cwd=head)
    git("reset", "-q", "--hard", dev, cwd=head)
    (head / "b").write_text("b", encoding="utf-8")
    git("add", "b", cwd=head)
    git("commit", "-qm", "b", cwd=head)
    old_tip = git("rev-parse", "HEAD", cwd=head)
    git("commit", "-q", "--allow-empty", "-m", "same tree", cwd=head)

    def base_for(before: str, event: str = "push", cwd: Path = head) -> tuple[str, str]:
        output = tmp_path / "output"
        output.write_text("", encoding="utf-8")
        env = {"PATH": os.environ["PATH"], "EVENT": event, "BEFORE": before}
        done = subprocess.run(
            ["bash", "-c", script],
            cwd=cwd,
            env={**env, "GITHUB_OUTPUT": str(output), "HOME": str(tmp_path)},
            capture_output=True,
            text=True,
        )
        return output.read_text(encoding="utf-8").strip(), done.stdout

    # The branch is ahead of dev, as v2 is: its own old tip is never the base.
    for before in (old_tip, rewritten):
        sha, printed = base_for(before)
        assert sha == f"sha={dev}"
        assert "identical trees" not in printed

    # dev holds the pushed commit.
    git("push", "-q", "origin", "HEAD:refs/heads/landed", cwd=head)
    git("checkout", "-q", "--detach", cwd=origin)
    git("branch", "-f", "dev", "landed", cwd=origin)
    sha, printed = base_for(old_tip)
    assert sha == f"sha={old_tip}"
    assert "identical trees" in printed
    head_sha = git("rev-parse", "HEAD", cwd=head)
    no_base = f"::error title=v1 wire gate::no base to compare {head_sha} with: dev holds it"
    for before, event, why in [
        (rewritten, "push", f"its old tip {rewritten} is no ancestor of it, as after a force push"),
        ("0" * 40, "push", "the push created the branch, so it has no old tip"),
        ("", "push", "the push created the branch, so it has no old tip"),
        ("1" * 40, "push", f"its old tip {'1' * 40} is not in the clone"),
        (old_tip, "pull_request", "only a push has an old tip to compare with"),
    ]:
        sha, printed = base_for(before, event)
        assert (sha, printed.strip()) == ("", f"{no_base}, and {why}")
    git("branch", "-f", "dev", dev, cwd=origin)

    # A head that shares no history with dev, and a shallow clone, each name the commits.
    git("checkout", "-q", "--orphan", "unrelated", cwd=head)
    git("commit", "-qm", "unrelated", cwd=head)
    unrelated = git("rev-parse", "HEAD", cwd=head)
    sha, printed = base_for(old_tip)
    assert (sha, printed.strip()) == (
        "",
        f"::error title=v1 wire gate::{unrelated} and dev's tip {dev} have no merge base: "
        "the branch shares no history with dev",
    )
    git("checkout", "-q", "feature", cwd=head)
    shallow = tmp_path / "shallow"
    git(
        "clone", "-q", "--depth", "1", "-b", "feature", f"file://{head}", str(shallow), cwd=tmp_path
    )
    git("remote", "set-url", "origin", f"file://{origin}", cwd=shallow)
    sha, printed = base_for(old_tip, cwd=shallow)
    assert (sha, printed.strip()) == (
        "",
        f"::error title=v1 wire gate::the clone of {head_sha} is shallow, so its merge base "
        f"with dev's tip {dev} cannot be found; check it out with fetch-depth: 0",
    )

    listed = origin / "scripts" / "v1_wire_gate_data" / "uncovered.json"
    listed.parent.mkdir(parents=True)
    listed.write_text('{"operations": {}}', encoding="utf-8")
    git("checkout", "-qb", "v2", cwd=origin)
    git("add", ".", cwd=origin)
    git("commit", "-qm", "list", cwd=origin)
    output = tmp_path / "output"
    output.write_text("", encoding="utf-8")
    subprocess.run(
        ["bash", "-c", script],
        cwd=head,
        env={
            "PATH": os.environ["PATH"],
            "EVENT": "pull_request",
            "BEFORE": "",
            "TARGET": "v2",
            "GITHUB_OUTPUT": str(output),
            "HOME": str(tmp_path),
        },
        capture_output=True,
        check=True,
    )
    assert "ratchet=--ratchet-list=target-uncovered.json" in output.read_text(encoding="utf-8")
    assert (tmp_path / "target-uncovered.json").read_text(encoding="utf-8") == (
        '{"operations": {}}'
    )


def test_a_route_that_begins_to_redirect_answers_its_redirect() -> None:
    from fastapi import FastAPI
    from fastapi.responses import RedirectResponse
    from fastapi.testclient import TestClient

    from scripts import v1_wire_gate_probe as probe

    app = FastAPI()
    app.add_api_route("/h", lambda: RedirectResponse("/h2", status_code=307), methods=["GET"])
    app.add_api_route("/h2", lambda: {"ok": True}, methods=["GET"])
    answered = probe.answer(TestClient(app), {"method": "GET", "path": "/h"})
    assert answered["status"] == 307
    assert answered["headers"]["location"] == "/h2"


def test_read_counts_ignore_batching_and_keep_each_extra_read() -> None:
    import random

    obs = "https://un.example/core/api/v2/observation"
    node = "https://g.example/core/api/v2/node"
    model = "https://model.example/v1/generate"
    dcids = [f"v{n}" for n in range(12)]

    def counted(seed: int, *, extra: list[str] = (), doubled: bool = False) -> dict:
        draws = random.Random(seed)
        order = dcids + list(extra)
        draws.shuffle(order)
        cut = draws.randint(1, len(order) - 1)
        transport.READS.clear()
        # A dcid read in two overlapping batches on one tree.
        for batch in (order[:cut], order[cut:], order[:1]):
            query = "&".join(
                ["select=variable", "select=entity"] + [f"variable.dcids={d}" for d in batch]
            )
            for request in (
                httpx.Request("GET", f"{obs}?entity.dcids=country%2FKEN&{query}"),
                httpx.Request(
                    "POST", node, content=json.dumps({"nodes": batch, "property": "->name"})
                ),
            ):
                transport.count(request)
        for _ in range(2 if doubled else 1):
            transport.count(httpx.Request("POST", model, content=b'{"prompt": "ODA to Kenya"}'))
        return {"reads": {"search": dict(transport.READS)}}

    assert gate.judge(counted(1), counted(2), masks=[], allowed={})[0] == []
    assert not any("/v2/node" in item for item in counted(1)["reads"]["search"])
    extra, _ = gate.judge(counted(1), counted(3, extra=["v12"]), masks=[], allowed={})
    assert [line.split("\n")[0].rsplit(" ", 1)[1] for line in extra] == ["variable.dcids=v12"]
    twice, _ = gate.judge(counted(1), counted(1, doubled=True), masks=[], allowed={})
    assert [line.split("\n")[1:] for line in twice] == [["  base: 1", "  head: 2"]]


def test_a_replayed_answer_counts_its_read_items(tmp_path: Path) -> None:
    url = "https://up.example/a"
    path = tmp_path / "leg.json.gz"
    transport.save(recorded(url), path, commits=["c0ffee"], day="2026-12-18")
    transport.READS.clear()
    with transport.exchanges(path, mode="replay"):
        for _ in range(3):
            httpx.post(url, content=b"")
    assert dict(transport.READS) == {
        f"POST {url}? {__import__('hashlib').sha256(b'').hexdigest()}": 3
    }


def test_component_writes_defaulting_on_fails_against_its_recorded_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dfo_apis.stores.database.component_live import ComponentWriteSettings
    from scripts import v1_wire_gate_probe as probe

    name = "dfo_apis.stores.database.component_live.ComponentWriteSettings"
    pointer = f"/static/settings/{name}"
    monkeypatch.delenv("DFO_V2_COMPONENT_WRITES", raising=False)
    allowed = json.loads((gate.DATA / "differences.json").read_text(encoding="utf-8"))
    (entry,) = [e for e in allowed["strict"] if e["pointer"] == pointer]

    def failures_at(values: dict) -> list[str]:
        base, head = {"static": {"settings": {}}}, {"static": {"settings": {name: values}}}
        found, _ = gate.judge(base, head, masks=[], allowed={"strict": [entry]})
        return [line.split("\n")[0] for line in found]

    assert failures_at(probe.settings_values(ComponentWriteSettings())) == []
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    assert failures_at(probe.settings_values(ComponentWriteSettings())) == [
        f"difference at {pointer}",
        f"stale strict entry {pointer}: matches nothing, and the base still holds its "
        "recorded base value",
    ]
