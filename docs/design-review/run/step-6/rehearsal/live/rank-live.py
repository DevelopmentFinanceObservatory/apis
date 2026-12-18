import hashlib
import io
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pyarrow.parquet as pq

root = Path(__file__).parent
run = Path(sys.argv[1])
check = sys.argv[2]
api = "http://127.0.0.1:58090"
base = "spec_7f535e528a2a527aa54b316d4eccbb6e"
unchanged_rank = "spec_f3dd3a1920b502f0f0c6d86961fe8684"
expect = {"country/KEN": 312800000, "country/NGA": 271500000, "country/GHA": 149900000}
caller = {"X-DFO-Caller-Principal": "local-caller-principal", "X-DFO-Caller": "user:" + "3" * 32}
seeds = json.loads((run / "runs/local-stack/seeded.json").read_text())
assert (
    next(item["spec_id"] for item in seeds if item["name"] == "oda_germany_to_kenya_ghana_nigeria")
    == base
)

with httpx.Client(base_url=api, timeout=90, trust_env=False, headers=caller) as client:

    def call(method, path, statuses, **kwargs):
        response = client.request(method, path, **kwargs)
        print(method, path, response.status_code, flush=True)
        assert response.status_code in statuses, (response.status_code, response.text[:2000])
        return response

    def base_control():
        response = call(
            "POST",
            f"/v2/datasets/{base}/versions",
            (200, 201),
            json={},
            headers={"Prefer": "wait=60"},
        )
        version = response.json()["id"]
        source = call(
            "GET", f"/v2/datasets/{base}/versions/{version}/data?format=json", (200,)
        ).json()["items"]
        actual = {
            row["financingRecipient"]: row["value"]
            for row in source
            if row["time_period"] == "2023"
        }
        assert len(source) == 18 and actual == expect, (len(source), actual)
        print(
            "Baseline dataset:",
            base,
            version,
            len(source),
            "rows. Latest period:",
            actual,
            flush=True,
        )
        return version

    def output(rows):
        assert rows and {row["time_period"] for row in rows} == {"2023"}
        assert all(not any(column.endswith("_party_kind") for column in row) for row in rows), rows[
            0
        ]
        values = {row["financingRecipient"]: row["value"] for row in rows}
        assert len(rows) == len(values)
        return values

    def rank(input_version, *, background, limit=None):
        step = {"as": "top", "op": "rank", "input": "aid", "by": "value"}
        expected = expect.copy()
        if limit is not None:
            step["limit"] = limit
            expected.pop("country/GHA")
        body = {"derive": {"inputs": {"aid": base}, "steps": [step]}}
        first = call("POST", "/v2/datasets", (201,), json=body)
        dataset = first.json()
        if limit is None:
            assert dataset["id"] == unchanged_rank
        assert dataset["kind"] == "derived"
        replay = call("POST", "/v2/datasets", (200,), json=body)
        location = first.headers["location"]
        assert replay.json()["id"] == dataset["id"] and location == "/v2/datasets/" + dataset["id"]
        assert call("GET", location, (200,)).json()["id"] == dataset["id"]
        suffix = "/versions?priority=background" if background else "/versions"
        prefer = {"Prefer": "wait=60"}
        if background:
            build = call("POST", location + suffix, (202,), json={}, headers=prefer)
            job_location = build.headers["location"]
            deadline = time.monotonic() + 70
            while True:
                job = call("GET", job_location, (200,), headers=prefer).json()
                if job["status"] in {"succeeded", "failed"}:
                    break
                assert time.monotonic() < deadline, job
                time.sleep(0.5)
            if check == "red":
                assert job["status"] == "failed" and job["problem"]["code"] == "internal_error", job
                (root / "logs/red-job.json").write_text(json.dumps(job, indent=2))
                print(
                    f"Known failure reproduced: {job['id']}, {job['problem']['code']}, trace {job['problem']['trace_id']}",
                    flush=True,
                )
                return
            assert job["status"] == "succeeded", job
            version = job["result"]["version"]
        else:
            version = call("POST", location + suffix, (201,), json={}, headers=prefer).json()["id"]
        path = f"{location}/versions/{version}"
        facts = call("GET", path, (200,)).json()
        assert facts["id"] == version and facts["inputs"] == {"aid": input_version}
        assert (
            facts["resolved_periods"]["rule"] == "half1"
            and facts["resolved_periods"]["period"] == "2023"
        ), facts["resolved_periods"]
        json_rows = call("GET", path + "/data?format=json", (200,)).json()["items"]
        assert output(json_rows) == expected, json_rows
        redirect = call("GET", path + "/data?format=parquet", (302,))
        url = urlsplit(redirect.headers["location"])
        assert url.netloc == urlsplit(api).netloc and url.path.startswith("/download/storage/v1/b/")
        downloaded = call("GET", redirect.headers["location"], (200,)).content
        digest = hashlib.sha256(downloaded).hexdigest()
        assert digest == facts["files"]["parquet"]["sha256"]
        table = pq.ParquetFile(io.BytesIO(downloaded))
        assert output(table.read().to_pylist()) == expected
        mode = "background-all" if background else "foreground-top-two"
        (root / f"logs/{mode}.parquet").write_bytes(downloaded)
        (root / f"logs/{mode}.json").write_text(
            json.dumps({"facts": facts, "rows": json_rows}, indent=2)
        )
        print(
            "Rank reproduced:",
            mode,
            dataset["id"],
            version,
            facts["resolved_periods"],
            expected,
            digest,
            flush=True,
        )

    base_version = base_control()
    rank(base_version, background=True)
    if check != "red":
        rank(base_version, background=False, limit=2)
