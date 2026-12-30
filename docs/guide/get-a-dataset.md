---
description: Build, download, edit, and return to a DFO dataset.
---

# How to get a dataset

A dataset id becomes a file through `POST /v2/datasets/{id}/versions`. The request returns the stored version when it is current and builds one when it isn't.

You need `curl`, `jq`, and `unzip`, [uv](https://docs.astral.sh/uv/) for the Python script, and the address of the API.

```bash
export DFO_API=https://developmentfinance.org
```

## Get a dataset id

Ask a question and keep the id. [How to resolve a question](resolve-a-question.md) covers questions with more than one reading.

```bash
curl -fsS "$DFO_API/v2/search/resolve" \
  -H "Content-Type: application/json" \
  -d '{"question": "ODA disbursements from Germany to Nigeria for basic health care"}' \
  > answer.json

dataset="$(jq -er '.parts[0] | select(.status == "definite") | .dataset.id' answer.json)"
echo "$dataset"
```

```text
spec_cbbf3182f63b82514876a277dd850bad
```

## Request a version

```bash
curl -fsS "$DFO_API/v2/datasets/$dataset/versions" \
  -H "Content-Type: application/json" \
  -d '{}' \
  > version.json

jq '{id, unit: .unit.label, coverage, files: (.files | map_values(.state))}' version.json
```

```json
{
  "id": "cv_8f2635c1fa9b5e23616c82601611282a",
  "unit": "Current US dollars",
  "coverage": {
    "to": 2025,
    "from": 1995,
    "rows": 32,
    "places": 1,
    "series": 5,
    "gaps_known": true
  },
  "files": {
    "bundle": "stored",
    "csv": "stored",
    "frame": "stored",
    "parquet": "stored",
    "xlsx": "stored"
  }
}
```

| Status | Meaning |
| --- | --- |
| `200` | The version was already stored. |
| `201` | The version was built while you waited. |
| `202` | The build is running. The body is a [job](#wait-for-a-long-build). |

The body also has `series`, with the first, latest, lowest, and highest value of each `series`, and `citation`, with the source, its link, and its licence. Read `warnings` where the version has any.

## Download a file

```bash
version="$(jq -r '.id' version.json)"

curl -fsSL "$DFO_API/v2/datasets/$dataset/versions/$version/data?format=bundle" -o bundle.zip
unzip -Z1 bundle.zip
```

```text
data/oecd-creditor-reporting-system.csv
CITATION.cff
README.md
SOURCES.md
data/codes.csv
datapackage.json
definition.json
request.json
```

`format` takes these values.

| Format | Contents |
| --- | --- |
| `csv` | The rows, with a name beside each code. This is the default. |
| `parquet` | The same rows and columns, with typed values. |
| `xlsx` | The same rows and columns as a spreadsheet. A version with too many rows for a sheet answers `422 too_many_rows`. |
| `bundle` | A zip of the CSV, the names of its codes, a readme, and the citation. |
| `json` | The same rows in pages. |

A file answers `302` with a link that lasts five minutes, so follow redirects (`-L`) and store the API's address in place of the final one. A file can be `pending` for a few seconds after a build. Its link then answers `503` with a `Retry-After` header.

To read rows without a file, page through them as JSON. Send `next_page_token` back as `page_token` until a page has none. A page has 50 rows unless `page_size` asks for up to 500.

```bash
curl -fsS "$DFO_API/v2/datasets/$dataset/versions/$version/data?format=json&page_size=2" \
  | jq '[.items[] | {time_period, value, unit_label, provenance_label}]'
```

```json
[
  {
    "time_period": "2015",
    "value": 111870.0,
    "unit_label": "Current US dollars",
    "provenance_label": "OECD Creditor Reporting System (CRS)"
  },
  {
    "time_period": "2016",
    "value": 70773.0,
    "unit_label": "Current US dollars",
    "provenance_label": "OECD Creditor Reporting System (CRS)"
  }
]
```

## Wait for a long build

A version request waits 25 seconds. Send `Prefer: wait=60` to wait for up to a minute. A build that takes longer answers `202` with a job, like this one for the GDP of every country.

```json
{
  "id": "job_01MB4FZ76MQB78XVV3K6Z2VZCF",
  "kind": "build",
  "dataset": {
    "id": "spec_9617e5c155c6a59d38fe3cfd6f42b6a9",
    "href": "/v2/datasets/spec_9617e5c155c6a59d38fe3cfd6f42b6a9"
  },
  "status": "running",
  "done": false,
  "progress": {
    "rows_written": 0,
    "rows_estimated": 0
  },
  "created_at": "2026-12-30T22:08:44Z"
}
```

Read `GET /v2/jobs/{id}` until `done` is `true`. The job then has a `result`, whose `href` is the finished version, or a `problem`. This script builds a dataset, waits for its job if there is one, and saves the CSV.

```python title="get_dataset.py"
import os
import sys
from pathlib import Path

import httpx

dataset = sys.argv[1]

with httpx.Client(base_url=os.environ["DFO_API"], timeout=90) as client:
    response = client.post(f"/v2/datasets/{dataset}/versions", json={})
    response.raise_for_status()

    if response.status_code == 202:
        job = response.json()
        while not job["done"]:
            response = client.get(f"/v2/jobs/{job['id']}", headers={"Prefer": "wait=60"})
            response.raise_for_status()
            job = response.json()
        if "result" not in job:
            raise RuntimeError(job["problem"])
        files = job["result"]["files"]
    else:
        files = response.json()["files"]

    data = client.get(files["csv"]["href"], follow_redirects=True)
    data.raise_for_status()

Path("data.csv").write_bytes(data.content)
print(len(data.text.splitlines()) - 1, "rows")
```

```bash
uv run --with httpx python get_dataset.py "$dataset"
```

```text
32 rows
```

A build has a largest size, 300,000 rows for a caller without a key. A larger one answers `401` with the cause `build_over_anonymous_cap` and the estimated size. Ask for fewer places or years, or send a key.

## Change the unit, years, or parties

Post an edit to `/v2/datasets`. `base` is the dataset to start from and `set` is what to change. The result is another dataset, and the base stays as it is.

```bash
jq -n --arg base "$dataset" '{
  base: $base,
  set: {
    window: {kind: "range", from: 2015, to: 2025},
    unit: {currency: "EUR", prices: "constant", base_year: 2024}
  }
}' \
  | curl -fsS "$DFO_API/v2/datasets" -H "Content-Type: application/json" -d @- \
  > edited.json

jq '{id, window: .definition.window, unit: .definition.unit}' edited.json
```

```json
{
  "id": "spec_e406a1c2ac9e726e2ae4a209f36766b9",
  "window": {
    "from": 2015,
    "kind": "range",
    "to": 2025
  },
  "unit": {
    "base_year": 2024,
    "currency": "EUR",
    "prices": "constant"
  }
}
```

`GET /v2/datasets/{id}/options` lists what an edit can choose from. `axis` is `provider`, `recipient`, `place`, `source`, `unit`, `method`, `currency`, or `base_year`, or one of the dataset's code dimensions, such as `crsPurpose`. `base_year` also needs `currency`, as in `axis=base_year&currency=EUR`. An axis the dataset doesn't take answers `400`, and `detail` lists the ones it does.

```bash
curl -fsS "$DFO_API/v2/datasets/$dataset/options?axis=provider&page_size=2" \
  | jq -c '.items[] | {id, label, coverage, edit: .edits[0].edit.set}'
```

```json
{"id":"EuropeanUnionInstitutions","label":"European Union institutions","coverage":{"from":2009,"to":2023},"edit":{"roles":{"provider":["EuropeanUnionInstitutions"]}}}
{"id":"Gavi","label":"Gavi, the Vaccine Alliance","coverage":{"from":2007,"to":2022},"edit":{"roles":{"provider":["Gavi"]}}}
```

Each option an edit can choose has `edits`, whose `edit` is ready to post to `/v2/datasets`.

## Calculate from a dataset

The API can rank, add up, compare, and measure growth, and it stores the result as a dataset. This finds the five largest providers of aid to Kenya in 2022.

```bash
curl -fsS "$DFO_API/v2/search/resolve" \
  -H "Content-Type: application/json" \
  -d '{"question": "Top 5 donors to Kenya in 2022"}' \
  > donors.json

jq '{derive: {
  inputs: {aid: .parts[0].dataset.id},
  steps: [{as: "top", input: "aid", op: "rank", by: "value", limit: 5}]
}}' donors.json \
  | curl -fsS "$DFO_API/v2/datasets" -H "Content-Type: application/json" -d @- \
  > derived.json

curl -fsS "$DFO_API/v2/datasets/$(jq -r '.id' derived.json)/versions" \
  -H "Content-Type: application/json" \
  -d '{}' \
  > top.json

jq -r '.sentence, (.preview | sort_by(-.value)[] | "\(.value) \(.financingProvider)")' top.json
```

```text
Ranked providers by net disbursements to Kenya for official development assistance, keeping the top 5.
938795140.0 International Development Association
590766301.0 United States of America
230162811.0 Global Fund
185715457.0 Japan
125575055.0 European Union institutions
```

The rows of a ranking are not in order of value, so sort them as the last line does. `op` is `rank`, `aggregate`, `growth`, `share`, `compare`, `join`, or `filter`. A calculation takes up to 8 inputs and 20 steps, and a step can read the result of an earlier one by its `as`. The [OpenAPI document](conventions.md#openapi-document) lists the members of each step.

## Return to a version

List the stored versions of a dataset, newest first.

```bash
curl -fsS "$DFO_API/v2/datasets/$dataset/versions" \
  | jq '.items[] | {id, built_at, retention, expires_at}'
```

```json
{
  "id": "cv_8f2635c1fa9b5e23616c82601611282a",
  "built_at": "2026-12-30T22:07:59Z",
  "retention": "temporary",
  "expires_at": "2027-01-29T22:07:59Z"
}
```

`retention` says how long a version is kept.

| Retention | Kept |
| --- | --- |
| `temporary` | Until `expires_at`. |
| `kept` | While something made from it, such as a chart, needs it. |
| `permanent` | For good. |

An expired version answers `410 version_expired`. The problem's `next` has the request that rebuilds it, which is the one below. The rebuild returns the same id if the source hasn't changed. If it has, the body gives the new id, and `requested` and `changed` say which version you asked for and what moved.

```bash
curl -fsS "$DFO_API/v2/datasets/$dataset/versions" \
  -H "Content-Type: application/json" \
  -d "{\"rebuild\": \"$version\"}" \
  | jq '{id, requested, changed}'
```

```json
{
  "id": "cv_8f2635c1fa9b5e23616c82601611282a",
  "requested": null,
  "changed": null
}
```

A version that DFO has withdrawn answers `410 version_withdrawn`, or `410 version_replaced` with its successor in `next`.

## Cite a version

`cite_as` is the link to publish. It opens a page about the version in a browser and returns the version's facts to a program. Add `/data` for the CSV.

```bash
curl -fsSL "$DFO_API/v/$version/data" | wc -l
```

```text
33
```

## Next

[API conventions](conventions.md) covers keys, limits, and errors. [How the API fits together](concepts.md) explains when rows can be added together.
