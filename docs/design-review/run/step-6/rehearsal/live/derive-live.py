import hashlib
import io
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pyarrow.parquet as pq

root = Path("__WORK__")
api = "http://127.0.0.1:58090"
background = "background" in sys.argv
compare = "compare" in sys.argv
seeded = json.loads((root / "apis/runs/local-stack/seeded.json").read_text())
reading = "kenya_population" if compare else "oda_germany_to_kenya_ghana_nigeria"
input_id = next(x["spec_id"] for x in seeded if x["name"] == reading)
request = {
    "derive": {
        "inputs": {"aid": input_id},
        "steps": [{"as": "top", "op": "rank", "input": "aid", "by": "value"}],
    }
}
if compare:
    request = {
        "derive": {
            "inputs": {"aid": input_id, "other": input_id},
            "steps": [
                {
                    "as": "background_sum" if background else "foreground_sum",
                    "op": "compare",
                    "input": "aid",
                    "of": "other",
                    "operation": "sum",
                }
            ],
        }
    }
with httpx.Client(base_url=api, timeout=90, trust_env=False) as client:

    def call(method, path, status, **kwargs):
        response = client.request(method, path, **kwargs)
        print(method, path, response.status_code, flush=True)
        if response.status_code not in (status if isinstance(status, tuple) else (status,)):
            raise AssertionError(response.text[:3000])
        return response

    base = call("GET", f"/v2/datasets/{input_id}", 200).json()
    assert base["kind"] == "base"
    first = call("POST", "/v2/datasets", (200, 201), json=request)
    derived = first.json()
    print("Derived dataset:", derived["id"], "members:", derived.get("members"), flush=True)
    assert derived["kind"] == "derived" and derived["id"] != input_id
    again = call("POST", "/v2/datasets", 200, json=request)
    assert derived["id"] == again.json()["id"]
    ds_path = f"/v2/datasets/{derived['id']}"
    assert call("GET", ds_path, 200).json()["id"] == derived["id"]
    headers = {"Prefer": "wait=60"}
    if background:
        headers.update(
            {"X-DFO-Caller-Principal": "local-caller-principal", "X-DFO-Caller": "user:" + "3" * 32}
        )
    suffix = "/versions?priority=background" if background else "/versions"
    built = call("POST", ds_path + suffix, (200, 201, 202), json={}, headers=headers)
    if built.status_code == 202:
        job = built.headers["location"]
        result = call("GET", job, 200, headers=headers).json()
        assert result.get("status") == "succeeded", result
        version = result["result"]["version"]
    else:
        version = built.json()["id"]
    path = f"{ds_path}/versions/{version}"
    facts = call("GET", path, 200).json()
    assert facts["id"] == version and facts["inputs"].keys() == request["derive"]["inputs"].keys()
    items = call("GET", path + "/data?format=json", 200).json()["items"]
    assert items
    link = call("GET", path + "/data?format=parquet", 302).headers["location"]
    assert urlsplit(link).netloc == urlsplit(api).netloc
    data = call("GET", link, 200).content
    assert hashlib.sha256(data).hexdigest() == facts["files"]["parquet"]["sha256"]
    table = pq.ParquetFile(io.BytesIO(data)).read()
    assert len(items) == table.num_rows
    if compare:
        root_version = facts["inputs"]["aid"]
        base_data = call(
            "GET", f"/v2/datasets/{input_id}/versions/{root_version}/data?format=json", 200
        ).json()["items"]
        assert len(base_data) == len(items)
        assert sorted(float(item["value"]) for item in items) == sorted(
            float(item["value"]) * 2 for item in base_data
        )
    print(
        "Derived version:",
        version,
        "input versions:",
        facts["inputs"],
        "rows:",
        table.num_rows,
        "columns:",
        table.column_names,
        flush=True,
    )
    (root / "logs/derive-live-result.json").write_text(
        json.dumps({"dataset": derived, "version": facts, "rows": items}, indent=2)
    )
