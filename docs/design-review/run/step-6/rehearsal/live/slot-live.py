import json
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry

work = Path("__WORK__")
api = "http://127.0.0.1:58090"
project = (work / "project").read_text().strip()
compose = work / "apis/scripts/local-stack/compose.yaml"
seeded = json.loads((work / "apis/runs/local-stack/seeded.json").read_text())
input_id = next(x["spec_id"] for x in seeded if x["name"] == "oda_germany_to_kenya_ghana_nigeria")
fixture = work / "apis/scripts/local-stack/fixtures/readings.json"
updated_result = work / "logs/slot-refresh.json"
before_result = work / "logs/slot-before.json"
caller = {"X-DFO-Caller-Principal": "local-caller-principal", "X-DFO-Caller": "user:" + "4" * 32}


def card_intent(spec, version, stat_var):
    return {
        **BakedReleaseRegistry().pinned().minimal_intents["table"],
        "frame_ref": {"spec_id": spec, "content_version": version},
        "select": {"stat_var": f"dcid:{stat_var.removeprefix('dcid:')}"},
    }


def sql(statement: str, db: str) -> str:
    return subprocess.check_output(
        [
            "docker",
            "compose",
            "-p",
            project,
            "-f",
            str(compose),
            "exec",
            "-T",
            "postgres",
            "psql",
            "-XqAt",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            "dfo_local_migrator",
            "-d",
            db,
            "-c",
            statement,
        ],
        text=True,
    ).strip()


def state(share: str) -> str:
    assert re.fullmatch(r"[A-Za-z0-9]+", share)
    return sql(
        f"SELECT frame_content_version || ':' || freshness FROM presentation.share_slot_check WHERE share_id = '{share}'",
        "presentation",
    )


def recorded_hold(share: str) -> str:
    assert re.fullmatch(r"[A-Za-z0-9]+", share)
    return sql(
        f"SELECT holder_kind || ':' || version_id FROM datasets.hold WHERE holder_id LIKE '%{share}%' AND released_at IS NULL",
        "datasets",
    )


with httpx.Client(base_url=api, timeout=90, trust_env=False, headers=caller) as client:

    def call(method, path, status, **kwargs):
        response = client.request(method, path, **kwargs)
        print(method, path, response.status_code, flush=True)
        assert response.status_code in (status if isinstance(status, tuple) else (status,)), (
            response.text[:2000]
        )
        return response

    def build():
        return call(
            "POST",
            f"/v2/datasets/{input_id}/versions",
            (200, 201),
            json={},
            headers={"Prefer": "wait=60"},
        ).json()["id"]

    phase = sys.argv[1]
    if phase == "before":
        a = build()
        fixture_data = json.loads(fixture.read_text())
        reading = next(
            item
            for item in fixture_data["readings"]
            if item["name"] == "oda_germany_to_kenya_ghana_nigeria"
        )
        card = call(
            "POST",
            "/api/presentation/components",
            201,
            json={"intent": card_intent(input_id, a, reading["stat_var"])},
        ).json()
        share = call(
            "POST",
            "/api/presentation/shares",
            201,
            json={
                "cards": [{"component_id": card["component_id"], "revision": 1}],
                "latest": True,
            },
        ).json()
        share_id = share["id"]
        path = f"/api/presentation/shares/{share_id}/slots/1/data"
        response = call("GET", path, 200)
        initial = state(share_id)
        assert initial == f"{a}:current", initial
        hold = recorded_hold(share_id)
        assert hold == f"share:{a}", hold
        before = {
            "id": share_id,
            "version": a,
            "path": path,
            "data": response.json(),
            "etag": response.headers["etag"],
        }
        before_result.write_text(json.dumps(before, indent=2))
        print("Live share initially current:", share_id, a, hold, flush=True)
    elif phase == "change-fixture":
        data = json.loads(fixture.read_text())
        reading = next(
            item
            for item in data["readings"]
            if item["name"] == "oda_germany_to_kenya_ghana_nigeria"
        )
        (ghana,) = [
            s for s in reading["series"] if s["entities"]["financingRecipient"] == "country/GHA"
        ]
        points = ghana["points"]
        (position,) = [n for n, point in enumerate(points) if point[0] == "2023"]
        date, old = points[position]
        assert old == 149_900_000
        updated = 449_900_000
        points[position] = [date, updated]
        fixture.write_text(json.dumps(data, indent=2))
        assert re.fullmatch(r"spec_[a-f0-9]{32}", input_id)
        sql(
            f"UPDATE datasets.v2_dataset SET stale_at = clock_timestamp() WHERE dataset_id = '{input_id}' RETURNING dataset_id",
            "datasets",
        )
        print(
            "Updated only the disposable source fixture:",
            date,
            old,
            updated,
            "and marked its dataset stale",
            flush=True,
        )
    else:
        initial = json.loads(before_result.read_text())
        b = build()
        assert b != initial["version"], ("changed observation reused version", b)
        deadline = time.monotonic() + 35
        while time.monotonic() < deadline:
            status = state(initial["id"])
            if status == f"{b}:current":
                break
            time.sleep(0.5)
        else:
            raise AssertionError(("pass did not advance slot", status, b))
        response = call("GET", initial["path"], 200, headers={"If-None-Match": initial["etag"]})
        assert response.headers["etag"] != initial["etag"]
        assert response.headers["x-dfo-freshness"] == "current"
        assert response.json() != initial["data"]
        hold = recorded_hold(initial["id"])
        assert hold == f"share:{b}", hold
        job = sql(
            f"SELECT state FROM datasets.operation WHERE kind = 'pass' AND fingerprint = 'pass:{b}' ORDER BY created_at DESC LIMIT 1",
            "datasets",
        )
        assert job == "done", job
        updated_result.write_text(
            json.dumps(
                {
                    "from": initial["version"],
                    "to": b,
                    "state": status,
                    "data": response.json(),
                    "job_state": job,
                },
                indent=2,
            )
        )
        print(
            "Live slot pass published and served:",
            initial["version"],
            "->",
            b,
            hold,
            job,
            flush=True,
        )
