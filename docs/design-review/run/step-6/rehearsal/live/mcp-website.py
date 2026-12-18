"""Exercise the existing public tools against a local API while its source changes."""

import asyncio
import json
import os
import re
import socket
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import httpx2
import uvicorn
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import get_store
from common.service.auth import apply_gate
from fastapi import FastAPI
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.utilities.lifespan import combine_lifespans
from harness.public_mcp.combined import CHILDREN, build_combined_mcp
from harness.public_mcp.server.parent import children_start_once, public_http_app
from harness.settings import Settings

origin = "http://127.0.0.1:58090"
assert os.getenv("DFO_APIS_URL") == origin
seeded = json.loads(Path("apis/runs/local-stack/seeded.json").read_text())
base = next(d["spec_id"] for d in seeded if d["name"] == "oda_germany_to_kenya_ghana_nigeria")
before = json.loads(Path("logs/slot-before.json").read_text())["version"]


def change():
    env = dict(os.environ)
    env.pop("DFO_APIS_URL", None)
    env.pop("DFO_CALLER_PRINCIPAL", None)
    env["PYTHONPATH"] = str(Path("sdk/python/src").resolve())
    py = "apis/.venv/bin/python"
    for cmd in [
        ["bash", "feature-stack.sh", "stop-api"],
        [py, "slot-live.py", "change-fixture"],
        ["bash", "feature-write.sh", "start-v2"],
    ]:
        subprocess.run(cmd, check=True, env=env)


@asynccontextmanager
async def serving(parent):
    token = os.environ["DFO_REHEARSAL_TOKEN"]
    for service in (*CHILDREN, parent):
        apply_gate(service, token=token, disabled=False)
    children = [child.http_app(transport="streamable-http") for child in CHILDREN]
    combined = public_http_app(parent)
    app = FastAPI(
        lifespan=combine_lifespans(
            *[child.lifespan for child in children], children_start_once(combined.lifespan)
        )
    )
    app.mount("/mcp", combined)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 58093))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(75):
                while not server.started:
                    assert not task.done(), "MCP startup failed"
                    await asyncio.sleep(0.2)
            transport = StreamableHttpTransport(
                "http://127.0.0.1:58091/mcp", headers={"X-Forwarded-For": "127.0.0.1"}
            )
            async with Client(transport) as client:
                yield client
        finally:
            server.should_exit = True
            await task


_real_send = httpx2.AsyncClient.send


async def traced_send(self, request, *args, **kwargs):
    r = await _real_send(self, request, *args, **kwargs)
    if (
        request.url.host == "127.0.0.1"
        and request.url.path == "/v2/components"
        and request.method == "POST"
    ):
        body = json.loads(request.content)
        await r.aread()
        answer = r.json()
        if r.status_code == 201:
            assert answer["drawn_on"]["version"] == body["source"]["version"]
        print(
            "observed",
            body.get("kind"),
            body.get("source"),
            list(body.get("select", {})),
            r.status_code,
            {k: answer[k] for k in ("code", "detail", "pointer", "drawn_on") if k in answer},
            flush=True,
        )
    return r


httpx2.AsyncClient.send = traced_send


async def main():
    parent = build_combined_mcp(settings=Settings(mcp_api_token="local-test-only"))
    async with serving(parent) as client:
        store = get_store()
        tools = [tool.name for tool in await client.list_tools()]
        print("Admitted tools", tools, flush=True)
        assert "chart" in tools

        async def call(name, args):
            reply = await client.call_tool(name, args, raise_on_error=False)
            text = "\n".join(block.text for block in reply.content if hasattr(block, "text"))
            assert not reply.is_error, (name, text[:450])
            return text, reply.structured_content

        async def try_tool(name, args):
            r = await client.call_tool(name, args, raise_on_error=False)
            text = "\n".join(b.text for b in r.content if hasattr(b, "text"))
            print(
                name,
                "failed" if r.is_error else "ok",
                re.sub(r"https?://\S+", "[link]", text[:245]),
                flush=True,
            )
            return not r.is_error, text

        print("search and graph unavailable in this launcher")
        guide, _ = await call("get_skill", {"skill_id": "dfo"})
        assert "run_steps" in guide
        print("guide ok", len(guide), flush=True)
        text, _ = await call("get_data", {"spec_id": base})
        assert base in text
        pair = {"spec_id": base, "content_version": re.search("cv_[0-9a-f]{32}", text)[0]}
        frame = await store.get(FrameRef.model_validate(pair))
        current = before
        assert frame and frame[1].dataset_content_version == current
        print("source ok", current, flush=True)

        def read_original(version):
            response = (
                httpx.get(
                    f"{origin}/v2/datasets/{base}/versions/{version}/data?format=json",
                    trust_env=False,
                    timeout=60,
                )
                .raise_for_status()
                .json()
            )
            rows = [row for row in response["items"] if row["time_period"] == "2023"]
            assert len(rows) == 6 and len({r["financingRecipient"] for r in rows}) == 6
            return sorted(
                [(r["financingRecipient"], r["value"]) for r in rows],
                key=lambda item: (-item[1], item[0]),
            )[:5]

        original = read_original(current)
        assert [code.split("/")[1] for code, _ in original] == ["KEN", "NGA", "ETH", "UGA", "TZA"]
        await asyncio.to_thread(change)
        updated = (
            httpx.post(
                f"{origin}/v2/datasets/{base}/versions",
                json={},
                headers={"Prefer": "wait=60"},
                trust_env=False,
                timeout=90,
            )
            .raise_for_status()
            .json()["id"]
        )
        assert current != updated
        changed = read_original(updated)
        assert [code.split("/")[1] for code, _ in changed] == ["GHA", "KEN", "NGA", "ETH", "UGA"]
        print("change ok", current, updated, original, changed, flush=True)
        params = {
            "frame_ref": pair,
            "window_start": "2023",
            "window_end": "2023",
            "by": "financingRecipient",
            "n": 5,
        }
        text, _ = await call("run_steps", {"steps": [{"id": "top", "op": "top_n", "args": params}]})
        positions = [text.index(code) for code, _ in original]
        assert positions == sorted(positions) and "country/GHA" not in text, text[:320]
        (spec,) = set(re.findall("spec_[0-9a-f]{32}", text)) - {base}
        (cv,) = set(re.findall("cv_[0-9a-f]{32}", text)) - {current, pair["content_version"]}
        pair = {"spec_id": spec, "content_version": cv}
        print("rank ok", pair, flush=True)
        assert await store.get(FrameRef.model_validate(pair))
        export_ok, download = await try_tool("export_data", {"frame_ref": pair, "format": "csv"})
        if export_ok:
            assert f"http://127.0.0.1:58091/v2/datasets/{spec}/versions/{cv}" in download
            import csv
            import hashlib
            import io

            url = re.search("Link: (http://[^ ]+)", download)[1]
            response = httpx.get(url, trust_env=False, timeout=60)
            assert response.status_code == 302, response.status_code
            from urllib.parse import urlsplit

            dest = response.headers["location"]
            assert urlsplit(dest).netloc == "127.0.0.1:58090" and "/download/storage/" in dest
            buf = httpx.get(dest, trust_env=False, timeout=60).raise_for_status().content
            facts = (
                httpx.get(f"{origin}/v2/datasets/{spec}/versions/{cv}", trust_env=False)
                .raise_for_status()
                .json()
            )
            assert facts["inputs"] == {"data": current}
            assert hashlib.sha256(buf).hexdigest() == facts["files"]["csv"]["sha256"]
            rows = list(csv.DictReader(io.StringIO(buf.decode())))
            assert sorted([(r["financingRecipient"], float(r["value"])) for r in rows]) == sorted(
                original
            )
            print("download ok", len(buf), "bytes, SHA-256 and both values match", flush=True)
        chart_ok, chart = await try_tool("chart", {"frame_ref": pair})
        describe_ok = False
        if chart_ok:
            component = re.search(r"comp_[A-Za-z0-9_-]+", chart)[0]
            describe_ok, description = await try_tool("describe", {"ref": component})
            assert (
                component in description
                and "Ghana" not in description
                and all(
                    name in description
                    for name in ("Kenya", "Nigeria", "Ethiopia", "Uganda", "Tanzania")
                )
            )
        assert export_ok and chart_ok and describe_ok


if __name__ == "__main__":
    asyncio.run(main())
