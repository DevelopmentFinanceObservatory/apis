"""Replay the quickstart (the contract design section 3) and journeys (a) to (i) (section 6) against the mock.

Run: python replay_journeys.py [--port 8797]

Starts its own mock and stops it at the end. Plain HTTP with httpx, plus the real
`curl -L -d '{}'` and the failing `curl -L -X POST` of the quickstart. Each journey is
reported as replayed, partly replayed or not replayed, with the reason. The world is the
fixture `J` (fixtures/J.json); ids there keep the prefixes used by the quickstart (spec_5b0e, spec_c13e...).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from secrets import token_urlsafe

import httpx
import trial_server

HERE = Path(__file__).resolve().parent
PY = sys.executable
IDS = json.loads((HERE / "fixtures" / "J.json").read_text())["ids"]
TOKEN = {"Authorization": "Bearer eyJhbGciOiJFUzI1NiIs.trial"}


class Replay:
    def __init__(self, base: str) -> None:
        self.base = base
        self.http = httpx.Client(base_url=base, follow_redirects=False, timeout=30)
        self.steps: list[tuple[bool, str]] = []

    def check(self, ok: bool, what: str) -> bool:
        self.steps.append((bool(ok), what))
        return bool(ok)

    def call(self, method: str, path: str, **kw) -> httpx.Response:
        if method == "POST" and path.endswith("/versions") and "content" not in kw:
            kw.setdefault("json", {})
        if path.startswith("/w/"):  # an href the mock returned, already world-prefixed
            path = self.base.split("/w/")[0] + path
        return self.http.request(method, path, **kw)

    def create(
        self, body: dict, *, key: str | None = None, headers: dict | None = None
    ) -> httpx.Response:
        """Create a component under a new Idempotency-Key, or under `key` to retry a create."""
        sent = (TOKEN if headers is None else headers) | {
            "Idempotency-Key": key or token_urlsafe(24)
        }
        return self.call("POST", "/v2/components", json=body, headers=sent)


def curl(args: list[str]) -> tuple[int, str, str]:
    out = subprocess.run(
        ["curl", "-sS", "-o", "-", "-w", "\n%{http_code}", *args], capture_output=True, text=True
    )
    body, _, code = out.stdout.rpartition("\n")
    return int(code or 0), body, out.stderr


def quickstart(r: Replay) -> str | None:
    s = r.call("GET", "/v2")
    r.check(
        s.status_code == 200 and s.json().get("stability") == "preview",
        "GET /v2 -> 200, stability preview",
    )
    a = r.call("POST", "/v2/search/resolve", json={"question": "ODA from Germany to Kenya in 2022"})
    body = a.json()
    part = body["parts"][0]
    r.check(
        a.status_code == 200 and part["dataset"]["id"] == IDS["quickstart"] and "sentence" in part,
        "POST /v2/search/resolve -> 200, definite, names spec_5b0e..., part has its sentence (ruling 15)",
    )
    r.check(
        body["next"][0].keys() == {"method", "href", "body"}
        and body["next"][0]["method"] == "POST"
        and body["next"][0]["body"] == {}
        and body["next"][0]["href"].endswith(f"/v2/datasets/{IDS['quickstart']}/versions"),
        "next is a list whose first request reads the dataset's data (ruling 1)",
    )
    sid = IDS["quickstart"]
    v = r.call("POST", f"/v2/datasets/{sid}/versions", headers={"Prefer": "wait=25"}, json={})
    r.check(
        v.status_code == 200
        and "Content-Location" in v.headers
        and v.json()["series"][0]["latest"]["value"] == 301250000,
        "POST versions -> 200 with Content-Location and the facts",
    )
    v = r.call(
        "POST",
        f"/v2/datasets/{IDS['fresh201']}/versions",
        headers={"Prefer": "wait=25"},
        json={},
    )
    r.check(
        v.status_code == 201
        and "Location" in v.headers
        and v.headers.get("Preference-Applied") == "wait=25",
        "POST versions (none stored) -> 201, Location, Preference-Applied: wait=25",
    )
    v = r.call("POST", f"/v2/datasets/{IDS['job202']}/versions", headers={"Prefer": "wait=25"})
    r.check(
        v.status_code == 202 and v.headers.get("Retry-After") and v.json()["status"] == "running",
        "POST versions (build outlasts the wait) -> 202, Location, Retry-After, the job",
    )
    url = f"{r.base}/v2/datasets/{sid}/versions?format=csv"
    code, text, _ = curl(["-L", "-H", "Content-Type: application/json", "-d", "{}", url])
    r.check(
        code == 200 and "301250000" in text and text.startswith("stat_var,financingProvider"),
        f"curl -L -d '{{}}' -> {code}, the CSV with 301250000",
    )
    code, text, _ = curl(
        ["-L", "-X", "POST", "-H", "Content-Type: application/json", "-d", "{}", url]
    )
    r.check(code != 200, f"curl -L -X POST -> {code}: {text.strip()[:110]}")
    tool = subprocess.run(
        [
            PY,
            str(HERE / "dfo_tool.py"),
            "--base",
            r.base,
            "get_data",
            json.dumps({"question": "latest under-five mortality in Chad"}),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    world = r.base.rsplit("/", 1)[-1]
    record = json.loads((HERE / "runs" / world / "tools.jsonl").read_text().splitlines()[-1])
    r.check("103.3" in tool.stdout, "MCP: one get_data call states 103.3 (UN IGME)")
    r.check(
        len(record["http"]) == 2,
        f"MCP: The contract design says one answer read and one version request; the tool made "
        f"{len(record['http'])} HTTP calls ({', '.join(h['method'] + ' ' + h['path'][:40] for h in record['http'])})",
    )
    return None


def journey_a(r: Replay) -> str | None:
    invalid = r.call("POST", "/v2/search/resolve", json={"question": 42})
    r.check(
        invalid.status_code == 400 and invalid.json()["code"] == "request_invalid",
        "invalid request refused",
    )
    q = {"question": "aid from Germany to Kenya by sector 2022", "route": True}
    s = r.call("POST", "/v2/search/resolve", json=q, headers={"Accept": "text/event-stream"})
    events = [
        (
            blk.split("\n")[0].removeprefix("event: "),
            json.loads(blk.split("\n")[1].removeprefix("data: ")),
        )
        for blk in s.text.strip().split("\n\n")
    ]
    names = [e for e, _ in events]
    r.check(
        s.headers["content-type"].startswith("text/event-stream")
        and s.headers["cache-control"] == "no-store",
        "stream: text/event-stream, no-store",
    )
    r.check(names[0] == "accepted" and names[-1] == "result" and "part" in names, f"events {names}")
    buffered = r.call("POST", "/v2/search/resolve", json=q)
    r.check(buffered.headers["cache-control"] == "no-store", "buffered: no-store")
    r.check(events[-1][1] == buffered.json(), "result event equals the buffered body")
    offer = {"mode": "offer", "probability": 0.41}
    r.check(
        dict(events)["interpretation"].get("route") == offer
        and buffered.json().get("route") == offer,
        "route true -> the interpretation event and the answer have route",
    )
    part = buffered.json()["parts"][0]
    relations = {a["relation"] for a in part["alternatives"]}
    r.check(
        relations == {"measure", "related", "scope"}
        and part["open_axes"][0]["axis"] == "flow_type"
        and part["licence"]["label"].startswith("OECD"),
        "the definite part has alternatives (measure, related, scope), open_axes and licence",
    )
    return None


def journey_b(r: Replay) -> str | None:
    sid = IDS["sector"]
    o = r.call("GET", f"/v2/datasets/{sid}/options", params={"role": "recipient", "page_size": 20})
    r.check(
        o.status_code == 200 and o.json()["items"][0]["id"] == "country/KEN",
        "options role=recipient -> 200",
    )
    e = r.call(
        "POST",
        "/v2/datasets",
        json={"base": sid, "set": {"roles": {"recipient": ["country/KEN", "country/UGA"]}}},
    )
    r.check(
        e.status_code == 201 and e.json()["id"] == IDS["ke_ug"] and "Location" in e.headers,
        "set edit -> 201 Created, Location spec_c13e...",
    )
    bad = r.call(
        "POST", "/v2/datasets", json={"base": sid, "set": {"open_roles": ["gender_marker"]}}
    )
    r.check(
        bad.status_code == 422 and bad.json().get("alternatives"),
        "impossible set edit -> 422 with alternatives",
    )
    empty = r.call("POST", "/v2/datasets", json={"base": sid})
    r.check(
        empty.status_code == 400 and empty.json()["code"] == "request_invalid",
        "an edit with neither set nor clear -> 400 request_invalid",
    )
    return None


def journey_c(r: Replay) -> str | None:
    invalid = r.call("POST", f"/v2/datasets/{IDS['quickstart']}/versions", json={"extra": True})
    r.check(
        invalid.status_code == 400 and invalid.json()["code"] == "request_invalid",
        "invalid request refused",
    )
    v = r.call("POST", f"/v2/datasets/{IDS['quickstart']}/versions", headers={"Prefer": "wait=25"})
    r.check(v.status_code == 200, "stored version, facts -> 200 at once")
    f = r.call("POST", f"/v2/datasets/{IDS['quickstart']}/versions", params={"format": "csv"})
    loc = f.headers.get("location", "")
    g = r.call("GET", loc)
    r.check(
        f.status_code == 303
        and g.status_code == 302
        and "/storage/" in g.headers.get("location", ""),
        "stored version, file -> 303, then 302 to storage (no-store)",
    )
    r.check(g.headers.get("cache-control") == "no-store", "the 302 is no-store")
    return (
        "the inline build timing and the 202 for a build that outlasts the wait are timing claims; the mock "
        "decides 201 or 202 by fixture"
    )


def journey_d(r: Replay) -> str | None:
    sid = IDS["big"]
    v = r.call(
        "POST",
        f"/v2/datasets/{sid}/versions",
        params={"format": "parquet"},
        headers={**TOKEN, "Prefer": "wait=25"},
    )
    r.check(
        v.status_code == 202
        and v.headers.get("Retry-After")
        and "/jobs/" in v.headers.get("location", ""),
        "POST versions?format=parquet with a token -> 202, Location, Retry-After",
    )
    anon = r.call("POST", f"/v2/datasets/{sid}/versions", params={"format": "parquet"})
    r.check(
        anon.status_code == 401 and anon.json()["code"] == "unauthenticated",
        "the same without a token -> 401 unauthenticated (over 100,000 rows)",
    )
    j = r.call("GET", v.headers["location"], headers={"Prefer": "wait=60"})
    body = j.json()
    r.check(
        j.status_code == 200 and body["status"] == "succeeded" and body["result"]["version"],
        "GET job, Prefer: wait=60 -> 200 succeeded with result",
    )
    rows = r.call("GET", body["result"]["href"] + "/data", params={"format": "parquet"})
    store = httpx.get(r.base.split("/w/")[0] + rows.headers["location"])
    r.check(
        rows.status_code == 302 and store.content.startswith(b"PAR1"),
        "data?format=parquet -> 302, a Parquet file",
    )
    return None


def journey_e(r: Replay) -> str | None:
    invalid = r.call("POST", "/v2/search/resolve", json={"question": "x", "extra": True})
    r.check(
        invalid.status_code == 400 and invalid.json()["code"] == "request_invalid",
        "invalid request refused",
    )
    a = r.call(
        "POST", "/v2/search/resolve", json={"question": "latest under-five mortality in Chad"}
    )
    sid = a.json()["parts"][0]["dataset"]["id"]
    v = r.call("POST", f"/v2/datasets/{sid}/versions", headers={"Prefer": "wait=25"})
    r.check(
        v.status_code == 200
        and v.json()["series"][0]["latest"] == {"period": "2023", "value": 103.3},
        "two HTTP calls: answer, then version facts with series[0].latest 2023 103.3",
    )
    return None


def journey_f(r: Replay) -> str | None:
    derive = {
        "inputs": {"aid": IDS["ke_ug"]},
        "steps": [
            {
                "as": "top",
                "op": "rank",
                "input": "aid",
                "by": "value",
                "order": "desc",
                "limit": 10,
                "period": "latest",
            }
        ],
    }
    invalid_rank = {**derive, "steps": [{k: v for k, v in derive["steps"][0].items() if k != "by"}]}
    invalid = r.call("POST", "/v2/datasets", json={"derive": invalid_rank})
    r.check(invalid.status_code == 400, "rank without by refused")
    d = r.call("POST", "/v2/datasets", json={"derive": derive})
    r.check(d.status_code == 201 and "Location" in d.headers, "derive -> 201 Created, Location")
    v = r.call("POST", f"/v2/datasets/{d.json()['id']}/versions", headers={"Prefer": "wait=25"})
    facts = v.json()
    r.check(
        v.status_code == 201 and facts.get("inputs") and facts.get("resolved_periods"),
        "version -> 201 with inputs and resolved_periods",
    )
    return "the derived id is the mock's hash of the derive body, not spec_d9a2..."


def journey_g(r: Replay) -> str | None:
    body = {
        "kind": "bar",
        "title": "German aid to Kenya and Uganda by sector",
        "source": {"dataset": IDS["ke_ug"]},
        "select": {"series": "sector", "limit": 10},
    }
    key = token_urlsafe(24)
    c = r.create(body, key=key)
    made = c.headers.get("etag", "")
    r.check(
        c.status_code == 201 and re.fullmatch(r'"[0-9a-f]{64}"', made) is not None,
        "create component -> 201, ETag a digest of the body",
    )
    cid = c.json()["id"]
    again, reused = r.create(body, key=key), r.create({**body, "title": "Other"}, key=key)
    r.check(
        again.status_code == 200 and again.json()["id"] == cid,
        "create with the same Idempotency-Key and body -> 200 with the same component",
    )
    r.check(
        reused.status_code == 422 and reused.json()["code"] == "idempotency_key_reused",
        "the same Idempotency-Key with another body -> 422 idempotency_key_reused",
    )
    p = r.call(
        "PATCH",
        f"/v2/components/{cid}",
        headers={**TOKEN, "If-Match": made, "Content-Type": "application/merge-patch+json"},
        content=json.dumps({"title": "German aid by sector"}).encode(),
    )
    now = r.call("GET", f"/v2/components/{cid}", headers=TOKEN).headers.get("etag")
    r.check(
        p.status_code == 412 and p.json().get("current") == now and now != made,
        "PATCH with the ETag of revision 1 -> 412, current the ETag of revision 2",
    )
    n = r.call("PATCH", f"/v2/components/{cid}", headers=TOKEN, json={"title": "x"})
    r.check(n.status_code == 428, "PATCH without If-Match -> 428 precondition_required")
    page = r.create({"kind": "page", "items": [cid], "text": "Two charts"})
    opened = r.call("GET", f"/v2/components/{page.json()['id']}", params={"expand": "items"})
    r.check(
        page.status_code == 201
        and page.json()["live"] is True
        and isinstance(opened.json()["items"][0], dict),
        "page -> 201, live with an item of no fixed revision; one read with expand=items",
    )
    return "the 412 comes from the fixture's one-off edit by another session"


def journey_h(r: Replay) -> str | None:
    c = r.create(
        {"kind": "source", "source": {"dataset": IDS["ke_ug"], "version": IDS["ke_ug_cv"]}}
    )
    r.check(c.status_code == 201, "source component with a token -> 201")
    listing = r.call("GET", f"/v2/datasets/{IDS['ke_ug']}/versions")
    kept = next(i for i in listing.json()["items"] if i["version"] == IDS["ke_ug_cv"])
    r.check(
        kept["kept"] is True and kept["permanent"] is False and "expires_at" in kept,
        "the versions list shows the version kept, not permanent, with its expires_at",
    )
    source = {"dataset": IDS["ke_ug"], "version": IDS["ke_ug_cv"]}
    guest = r.create({"kind": "source", "source": source, "cite": True}, headers={})
    live = r.create({"kind": "source", "source": {"dataset": IDS["ke_ug"]}, "cite": True})
    r.check(
        guest.status_code == 400
        and live.status_code == 400
        and guest.json()["code"] == live.json()["code"] == "request_invalid",
        "cite true from a guest, and on a live source -> 400 request_invalid",
    )
    cite = r.create({"kind": "source", "source": source, "cite": True})
    one = r.call(
        "GET", f"/v2/datasets/{IDS['ke_ug']}/versions", params={"version": IDS["ke_ug_cv"]}
    )
    item = one.json()["items"][0]
    r.check(
        cite.status_code == 201
        and cite.json()["cite"] is True
        and item["permanent"] is True
        and item["kept"] is True
        and "expires_at" not in item,
        "cite true on a fixed source with a token -> 201, versions?version= shows permanent, "
        "kept, no expires_at",
    )
    since = r.call(
        "GET", f"/v2/datasets/{IDS['ke_ug']}/versions", params={"since": IDS["ke_ug_cv"]}
    )
    r.check(
        since.status_code == 200 and since.json()["items"] == [],
        "versions?since=cv_51ab... -> 200, no later version",
    )
    gone = r.call("GET", f"/v2/datasets/{IDS['ke_ug']}/versions/{IDS['ke_ug_old']}")
    body = gone.json()
    r.check(
        gone.status_code == 410
        and body["code"] == "version_expired"
        and isinstance(body.get("next"), list),
        "a version never kept -> 410 version_expired, next a list naming the rebuild",
    )
    return "a year later is not simulated; the expired version is a second version of spec_c13e..."


def journey_i(r: Replay) -> str | None:
    a = r.call("POST", "/v2/search/resolve", json={"question": "aid to Congo 2022"})
    cands = a.json()["parts"][0]["candidates"]
    r.check(
        a.status_code == 200 and all(isinstance(c["dataset"], dict) for c in cands),
        "ambiguous name -> 200 candidates, each naming its dataset as a reference (ruling 7)",
    )
    nd = r.call(
        "POST", "/v2/search/resolve", json={"question": "unemployment of young women in Tuvalu"}
    )
    part = nd.json()["parts"][0]
    r.check(
        nd.status_code == 200
        and part["status"] == "no_data"
        and "sentence" in part
        and "tokens" in part
        and {a["relation"] for a in part["alternatives"]} == {"nearest", "alternate"}
        and part["refusal"]["alternatives"][0]["relation"] == "edit",
        "a reading with no data -> 200, no_data part with sentence, tokens, refusal edits, "
        "and nearest and alternate readings",
    )
    hammer = Replay(r.base + "r")
    status = 200
    for _ in range(25):
        resp = hammer.call(
            "POST", "/v2/search/resolve", json={"question": "ODA from Germany to Kenya in 2022"}
        )
        status = resp.status_code
        if status == 429:
            break
    r.check(
        status == 429 and resp.headers.get("retry-after") and resp.json()["action"] == "retry",
        "the 21st answer in a minute without a token -> 429 rate_limited, Retry-After",
    )
    # The mock has no load or model to fail, so it fails on request (X-Mock-Fault).
    for code in ("capacity_exhausted", "model_unavailable"):
        busy = r.call(
            "POST",
            "/v2/search/resolve",
            json={"question": "ODA from Germany to Kenya in 2022"},
            headers={"X-Mock-Fault": code},
        )
        body = busy.json()
        r.check(
            busy.status_code == 503
            and body["code"] == code
            and body["action"] == "retry"
            and busy.headers.get("retry-after") == str(body["retry_after"]),
            f"the answer under {code} -> 503, action retry, Retry-After",
        )
    return None


JOURNEYS: list[tuple[str, Callable[[Replay], str | None]]] = [
    ("quickstart (section 3)", quickstart),
    ("(a) ask, streamed and buffered", journey_a),
    ("(b) refine", journey_b),
    ("(c) a small table in one step", journey_c),
    ("(d) a large table", journey_d),
    ("(e) an agent states a latest value", journey_e),
    ("(f) analysis steps", journey_f),
    ("(g) component and page", journey_g),
    ("(h) cite, keep, and reopen", journey_h),
    ("(i) failures a caller can act on", journey_i),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    ns = parser.parse_args()
    stamp = token_urlsafe(8)
    server, base = trial_server.start(ns.port)
    try:
        counts = {"replayed": 0, "partly replayed": 0, "not replayed": 0}
        for n, (name, fn) in enumerate(JOURNEYS):
            r = Replay(f"{base}/J-replay{stamp}x{n}")
            try:
                note = fn(r)
            except Exception as e:  # report any break as not replayed, with the reason
                r.check(False, f"{type(e).__name__}: {e}")
                note = None
            failed = [w for ok, w in r.steps if not ok]
            verdict = (
                "not replayed"
                if failed and len(failed) == len(r.steps)
                else (
                    "partly replayed" if failed or (note and "not replayed" in note) else "replayed"
                )
            )
            counts[verdict] += 1
            print(f"{name}: {verdict}")
            for ok, what in r.steps:
                print(f"   {'ok ' if ok else 'NO '} {what}")
            if note:
                print(f"   note: {note}")
        from validate_mock import check_http

        errors, responses = [], 0
        for log in (HERE / "runs").glob(f"J-replay{stamp}*/http.jsonl"):
            for line in log.read_text().splitlines():
                responses += 1
                errors += check_http(json.loads(line))
        print(f"contract check of {responses} logged responses: {len(errors)} errors")
        for e in errors:
            print("   ", e)
        print(json.dumps(counts))
        return int(bool(errors) or not responses or counts["replayed"] != len(JOURNEYS))
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    sys.exit(main())
