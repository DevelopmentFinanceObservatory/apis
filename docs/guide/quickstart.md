---
description: Turn a plain-English development-finance question into a file with three requests.
---

# Get started with the API

Ask a question, check what it was read as, then download the data. The example asks how much aid Germany gave Kenya in 2022. If you don't write code, you can get the same data from Get data on /data, or by asking an AI assistant connected to the DFO.

## What you need

You need `curl` and `jq`. The Python version also needs [uv](https://docs.astral.sh/uv/). Set the address of the API once.

```bash
export DFO_API=https://developmentfinance.org
```

Every request on this page runs without a key. Requests without one share a limit for each address. A key from your account on developmentfinance.org gives you the account's limits instead. Send it as `Authorization: Bearer <key>`. [Use an API key](../hub/build/keys-and-limits.md) covers creating one.

## Ask the question

```bash
curl -fsS "$DFO_API/v2/search/resolve" \
  -H "Content-Type: application/json" \
  -d '{"question": "ODA from Germany to Kenya in 2022"}' \
  > answer.json

jq '{status, parts: [.parts[] | {status, sentence, dataset: .dataset.id}]}' answer.json
```

The answer says what the question was read as.

```json
{
  "status": "definite",
  "parts": [
    {
      "status": "definite",
      "sentence": "Germany's net disbursements (bilateral flows) to Kenya for official development assistance in 2022. Current US dollars · OECD DAC2a.",
      "dataset": "spec_d837cdb9191156ec09cd2f69bd9e00a1"
    }
  ]
}
```

Read `sentence` before you use the data, because it names the measure, the parties, the years, the unit, and the source. `definite` means the question had one reading. `candidates` means it had several, which the part lists so that you can choose one. `no_data` means that no data match the question, and `unsupported` that the API can't answer it. [How to resolve a question](resolve-a-question.md) covers each one.

## Download the data

```bash
dataset="$(jq -r '.parts[0].dataset.id' answer.json)"

curl -fsSL "$DFO_API/v2/datasets/$dataset/versions?format=csv" \
  -H "Content-Type: application/json" \
  -d '{}' \
  -o data.csv

cut -d, -f2-6 data.csv
```

Germany's net disbursements to Kenya in 2022 were 75.0 million US dollars.

```text
financingProvider,financingRecipient,time_period,value,unit
country/DEU,country/KEN,2022,74954346.0,CurrencyUSD
```

The remaining columns name each code, the source, and the method.

`-L` follows the redirects to the file. Leave out `-X POST`, which would make `curl` repeat the `POST` at each redirect. `format` is `csv`, `parquet`, or `xlsx`.

A large dataset can take longer than the request waits. The response is then `202`, and `data.csv` contains a JSON job in place of the data. Send the same request again to wait for the same job.

## Cite the data

Without `format`, the same request answers with a description of the version.

```bash
curl -fsS "$DFO_API/v2/datasets/$dataset/versions" \
  -H "Content-Type: application/json" \
  -d '{}' \
  > version.json

jq '{id, built_at, retention, expires_at, cite_as, warnings}' version.json
```

```json
{
  "id": "cv_277f6bbf261f9a85e62847390b2f48e6",
  "built_at": "2026-12-30T22:05:48Z",
  "retention": "temporary",
  "expires_at": "2027-01-29T22:05:48Z",
  "cite_as": "https://developmentfinance.org/v/cv_277f6bbf261f9a85e62847390b2f48e6",
  "warnings": null
}
```

`id` names these exact data, and `cite_as` is the link to cite. `retention` says how long the version is kept, and `expires_at` when a `temporary` one goes. Read `warnings` before you publish. For example, `not_refreshed` means that newer data could not be read or are withheld, so the numbers are the last ones stored.

## Use Python instead

Save this script as `quickstart.py`. It asks the question, waits for the version, and prints the first five rows.

```python title="quickstart.py"
import csv
import os
import time

import httpx

with httpx.Client(base_url=os.environ["DFO_API"], timeout=120) as client:
    response = client.post(
        "/v2/search/resolve", json={"question": "ODA from Germany to Kenya in 2022"}
    )
    response.raise_for_status()
    part = response.json()["parts"][0]
    if part["status"] != "definite":
        raise RuntimeError(f"The question has no single reading: {part}")

    versions = f"/v2/datasets/{part['dataset']['id']}/versions"
    while True:
        response = client.post(versions, params={"format": "csv"}, json={}, follow_redirects=True)
        response.raise_for_status()
        if response.status_code != 202:
            break
        time.sleep(int(response.headers["Retry-After"]))

print(part["sentence"])
for row in list(csv.DictReader(response.text.splitlines()))[:5]:
    print(row["time_period"], row["value"], row["unit_label"])
```

```bash
uv run --with httpx python quickstart.py
```

```text
Germany's net disbursements (bilateral flows) to Kenya for official development assistance in 2022. Current US dollars · OECD DAC2a.
2022 74954346.0 Current US dollars
```

## Next

[How the API fits together](concepts.md) explains datasets, versions, indicators, and rows. [How to get a dataset](get-a-dataset.md) covers other units and years, long builds, and rankings.
