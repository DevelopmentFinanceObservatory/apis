"""Exercise the existing public tools against a local API while its source changes."""

import asyncio
import json
import os
import re
import secrets
import socket
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import get_store
from common.service.auth import apply_gate
from common.service.caller import supplied_caller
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
        ["bash", "feature-stack.sh", "start-v2"],
        [py, "slot-live.py", "verify"],
        [py, "fixed-rank.py"],
    ]:
        subprocess.run(cmd, check=True, env=env)


@asynccontextmanager
async def serving(parent):
    token = secrets.token_urlsafe(32)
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
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(75):
                while not server.started:
                    assert not task.done(), "MCP startup failed"
                    await asyncio.sleep(0.2)
            transport = StreamableHttpTransport(
                f"http://127.0.0.1:{port}/mcp/", headers={"Authorization": "Bearer " + token}
            )
            async with Client(transport) as client:
                yield client
        finally:
            server.should_exit = True
            await task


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

        text, payload = await call("get_data", {"spec_id": base})
        print("get_data returned", list(payload or {}), flush=True)
        pair = (payload or {}).get("frame_ref")
        if not pair:
            assert base in text, text[:240]
            pair = {"spec_id": base, "content_version": re.search("cv_[0-9a-f]{32}", text)[0]}
        frame = await store.get(FrameRef.model_validate(pair))
        assert frame and pair["spec_id"] == base
        assert frame[1].dataset_content_version == before
        print("read original", pair, before, flush=True)
        if not Path("logs/slot-refresh.json").exists():
            await asyncio.to_thread(change)
        expected = json.loads(Path("logs/fixed-rank.json").read_text())["from"]
        for op, params in [
            ("rank", {"rank_by": ["financingRecipient"], "limit": 2}),
            ("top_n", {"by": "financingRecipient", "n": 2}),
        ]:
            text, payload = await call(
                "run_steps",
                {
                    "steps": [
                        {
                            "id": "top",
                            "op": op,
                            "args": {
                                "frame_ref": pair,
                                "window_start": "2023",
                                "window_end": "2023",
                                **params,
                            },
                        }
                    ]
                },
            )
            assert "country/KEN" in text and "country/NGA" in text, text[:540]
            assert text.index("country/KEN") < text.index("country/NGA")
            (spec,) = set(re.findall("spec_[0-9a-f]{32}", text)) - {base}
            (cv,) = set(re.findall("cv_[0-9a-f]{32}", text)) - {before, pair["content_version"]}
            assert await store.get(FrameRef(spec_id=spec, content_version=cv))
            route = f"{origin}/v2/datasets/{spec}/versions/{cv}"
            facts = httpx.get(route, trust_env=False).raise_for_status().json()
            assert facts["inputs"] == {"data": before}
            rows = (
                httpx.get(route + "/data?format=json", trust_env=False)
                .raise_for_status()
                .json()["items"]
            )
            assert (
                sorted(
                    [[r["financingRecipient"], r["value"]] for r in rows], key=lambda item: -item[1]
                )
                == expected["ranking"]
            ), rows
            print(op, "matched", spec, cv, expected["ranking"], flush=True)
        print("MCP ranking passed", flush=True)


if __name__ == "__main__":
    with supplied_caller("user:" + "3" * 32):
        asyncio.run(main())
