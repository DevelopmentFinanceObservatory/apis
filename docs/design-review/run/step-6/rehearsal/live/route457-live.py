import json
import sys
from pathlib import Path

import httpx

work = Path("__WORK__")
site = "http://127.0.0.1:58091"
api = "http://127.0.0.1:58090"
seeded = json.loads((work / "apis/runs/local-stack/seeded.json").read_text())
input_id = next(x["spec_id"] for x in seeded if x["name"] == "oda_germany_to_kenya_ghana_nigeria")
legacy_version = next(
    x["content_version"] for x in seeded if x["name"] == "oda_germany_to_kenya_ghana_nigeria"
)
share = json.loads((work / "logs/slot-before.json").read_text())["id"]
legacy_slot = f"/api/v1/presentation/shares/{share}/slots/1/data"
known = f"/api/v1/datasets/{input_id}/{legacy_version}"
notice = "@1798761600"
sunset = "Thu, 01 Jul 2027 00:00:00 GMT"


def check(client, method, path, status, **kwargs):
    response = client.request(method, path, **kwargs)
    print(method, path, response.status_code, flush=True)
    assert response.status_code == status, (path, response.text[:700], str(response.headers))
    return response


with httpx.Client(base_url=site, trust_env=False, timeout=60) as client:
    if sys.argv[1] == "notice":
        data = check(client, "GET", known, 200)
        assert data.headers["deprecation"] == notice and data.headers["sunset"] == sunset
        assert data.json()["content_version"] == legacy_version
        slot = check(client, "GET", legacy_slot, 200)
        assert slot.headers["deprecation"] == notice and slot.headers["sunset"] == sunset
        assert slot.headers["x-dfo-freshness"] == "current"
        meta = check(client, "GET", f"/api/v1/presentation/shares/{share}", 200)
        assert "deprecation" not in meta.headers
    else:
        retired = [
            ("GET", known, f"/v2/datasets/{input_id}/versions/{legacy_version}"),
            (
                "GET",
                known + "?format=bundle&bundle=original",
                f"/v2/datasets/{input_id}/versions/{legacy_version}",
            ),
            ("GET", f"/api/datasets/{input_id}", f"/v2/datasets/{input_id}"),
            (
                "GET",
                "/api/v1/datasets/derived/ops_" + "a" * 32 + "/ocv_" + "b" * 32 + "/file",
                "/v2/datasets/ops_" + "a" * 32,
            ),
            (
                "GET",
                "/api/v1/presentation/components/cmp_local/revisions/3/data",
                "/v2/components/cmp_local?revision=3",
            ),
            ("POST", "/api/v1/presentation/shares", "/v2/openapi.json"),
            ("GET", legacy_slot, f"/v2/components/{share}?expand=items"),
            (
                "GET",
                "/api/v1/graph/documentation/dc/base/WDI",
                "/v2/graph/node/detail?id=dc%2Fbase%2FWDI",
            ),
            ("POST", "/api/v1/search/resolve", "/v2/openapi.json"),
        ]
        for method, path, next_href in retired:
            response = check(client, method, path, 410)
            problem = response.json()
            assert problem["code"] == "route_removed" and problem["action"] == "stop"
            assert problem["retryable"] is False
            assert problem["next"][0]["href"] == next_href, (path, problem)
            assert (
                "location" not in response.headers
                and response.headers["cache-control"] == "no-store"
            )
        head = check(client, "HEAD", known, 410)
        assert not head.content
        preflight = check(
            client,
            "OPTIONS",
            known,
            204,
            headers={
                "Origin": "http://127.0.0.1:58091",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert preflight.headers["access-control-allow-origin"] == "*"
        unknown_graph = check(client, "GET", "/api/v1/graph/unknown-local-path", 404)
        assert unknown_graph.json()["code"] == "not_found"
        explorer = check(client, "GET", "/api/v1/graph/schema", 404)
        assert explorer.json()["code"] != "route_removed"
        share_meta = check(client, "GET", f"/api/v1/presentation/shares/{share}", 200)
        assert share_meta.json()["id"] == share
        recovery = check(client, "GET", f"/v2/datasets/{input_id}", 200)
        assert recovery.json()["id"] == input_id
        openapi = check(client, "GET", "/v2/openapi.json", 200)
        assert openapi.json()["openapi"].startswith("3.")
print("Route 457", sys.argv[1], "probe passed", flush=True)
