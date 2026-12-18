"""Exercise the API operation required by MCP after a source changes."""

import hashlib
import io
import json
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pyarrow.parquet as pq

root = Path(__file__).parent
revision = json.loads((root / "logs/slot-refresh.json").read_text())
seeds = json.loads((root / "apis/runs/local-stack/seeded.json").read_text())
base = next(row["spec_id"] for row in seeds if row["name"] == "oda_germany_to_kenya_ghana_nigeria")
origin = "http://127.0.0.1:58090"
caller = {
    "X-DFO-Caller-Principal": "local-caller-principal",
    "X-DFO-Caller": "user:" + "3" * 32,
}
assert revision["from"] != revision["to"]


def values(rows):
    pairs = [(r["financingRecipient"], r["value"]) for r in rows if r["time_period"] == "2023"]
    assert pairs and len(dict(pairs)) == len(pairs)
    return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))


with httpx.Client(base_url=origin, trust_env=False, timeout=90, headers=caller) as client:

    def get(path):
        response = client.get(path)
        assert response.status_code == 200, (
            path,
            response.status_code,
            response.text[:300],
        )
        return response.json()

    def post(path, body):
        response = client.post(path, json=body, headers={"Prefer": "wait=60"})
        assert response.status_code in (200, 201), (
            path,
            response.status_code,
            response.text[:300],
        )
        return response.json()

    def top_two(version):
        path = f"/v2/datasets/{base}/versions/{version}/data?format=json"
        rows = get(path)["items"]
        assert len(rows) == 18 and len(values(rows)) == 3
        return values(rows)[:2]

    original = top_two(revision["from"])
    current = top_two(revision["to"])
    assert [key for key, _ in original] == ["country/KEN", "country/NGA"]
    assert [key for key, _ in current] == ["country/GHA", "country/KEN"]
    assert post(f"/v2/datasets/{base}/versions", {})["id"] == revision["to"]

    evidence = {}
    for key, expected in (("from", original), ("to", current)):
        version = revision[key]
        body = {
            "derive": {
                "inputs": {"aid": {"dataset": base, "version": version}},
                "steps": [
                    {
                        "as": "top",
                        "op": "rank",
                        "input": "aid",
                        "by": "value",
                        "limit": 2,
                    }
                ],
            }
        }
        dataset = post("/v2/datasets", body)
        assert dataset["kind"] == "derived"
        path = "/v2/datasets/" + dataset["id"] + "/versions"
        result = post(path, {})
        path += "/" + result["id"]
        facts = get(path)
        assert facts["inputs"] == {"aid": version}, facts["inputs"]
        rows = get(path + "/data?format=json")["items"]
        assert len(rows) == 2 and values(rows) == expected, rows
        link = client.get(path + "/data?format=parquet")
        assert link.status_code == 302
        url = urlsplit(link.headers["location"])
        assert (url.scheme, url.netloc) == ("http", "127.0.0.1:58090")
        assert url.path.startswith("/download/storage/v1/b/")
        downloaded = client.get(link.headers["location"])
        assert downloaded.status_code == 200
        digest = hashlib.sha256(downloaded.content).hexdigest()
        assert digest == facts["files"]["parquet"]["sha256"]
        table = pq.ParquetFile(io.BytesIO(downloaded.content)).read()
        assert table.num_rows == 2 and values(table.to_pylist()) == expected
        evidence[key] = {
            "input": version,
            "dataset": dataset["id"],
            "output": facts["id"],
            "ranking": expected,
            "sha256": digest,
        }
    for field in ("input", "dataset", "output", "sha256"):
        assert evidence["from"][field] != evidence["to"][field], field
    (root / "logs/fixed-rank.json").write_text(json.dumps(evidence, indent=2))
    print("Fixed version ranking verified after refresh", original, current)
