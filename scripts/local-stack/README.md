# Local stack

One command runs dfo-apis on your machine with no Google Cloud: Postgres 18 and fake-gcs-server in Docker, both stores migrated, and dfo-apis serving the Datasets and Presentation surfaces on `http://127.0.0.1:58083`. A seed registers five fixture definitions through v2, and a smoke script checks the v2 data path over HTTP.

```bash
just local-stack up      # containers, migrations, release and catalogue, dfo-apis
just local-stack seed    # register the five definitions
just local-stack smoke-v2  # check the /v2 data path
just local-stack down    # stop dfo-apis, remove the containers and runs/local-stack/
```

`just local-stack status` prints what is running. Each command runs `scripts/local-stack/stack.sh`, which needs Docker, `uv` and `curl`.

## Start

`up` starts the two containers of `compose.yaml` (project `dfo-local-stack`), creates the buckets `dfo-local-working` and `dfo-local-pinned` on the emulator, and runs `python -m dfo_apis.stores.database.migrate up` and `python -m dfo_apis.presentation.store.migrate up`. It then publishes the graph release and origin catalogue the test suite uses under `runs/local-stack/` (`publish_inputs.py`), with the catalogue's base table naming the fixture's population variable `Total population` where the test sample holds it empty. Last, it starts uvicorn on `local_app:create_app` in the background. It returns once `/v2` answers 200. The server log is `runs/local-stack/server.log`.

| Service         | Address                  |
| --------------- | ------------------------ |
| dfo-apis        | `http://127.0.0.1:58083` |
| Postgres 18     | `127.0.0.1:55418`        |
| fake-gcs-server | `http://127.0.0.1:54443` |

The containers keep no volume, so `down` discards every row and object, and the next `up` starts empty.

## Seed

`seed` registers every reading in `fixtures/readings.json` through `POST /v2/datasets`, using a pinned variable for a single-variable reading and a family definition for the CRS reading. It writes the resulting dataset ids and fixture row counts to `runs/local-stack/seeded.json`. It does not build versions. Repeating it reuses the same definitions.

The fixture's graph, SDMX observations, and coverage index are local doubles. Its values are synthesised and no production data is read.

## Smoke v2

`smoke-v2` runs against the v2 groups started by `up`. It checks the public data routes and the independent component and search-share holds. The search share is not a share of the component. This command includes an expiry and a permanent takedown of its disposable local version, so use a fresh local stack for each run.

The local stack runs no `recover` task, and a read or a join never dispatches a job that has a recorded dispatch again. `InProcessTaskClient` holds its tasks in memory, so a job whose task was waiting out its two seconds when dfo-apis stopped stays queued, and a repeat of its request joins it. A read still recovers a job whose lease lapsed or whose task create failed. To clear a lost task, run `just local-stack down` and `up`, which start from an empty database, and seed again.

The script checks every `/v2` and `/internal` response against `contract/v2/openapi.yaml` and covers these journeys over the seeded readings:

- Route 6 answers a base dataset with no `members`.
- Route 8 with `Prefer: wait` builds a version (201) and answers 200 with the same `cv_` on a repeat, and two concurrent requests share one build job.
- Routes 10 and 11 serve the version. Parquet and csv redirect and hash to the version's facts, xlsx and bundle answer 503 `file_pending` and then redirect, and the bundle holds `README.md` and `data/codes.csv`.
- A native table component and an independent search snapshot each keep the exact version, with a component hold and a share-specific pin. The search share does not contain the component.
- An expired version answers 410 `version_expired`, and `rebuild=` with its `cv_` stores it again with a later `built_at`.
- `python -m dfo_apis.maintenance.cli admin takedown` withdraws the kept version. Both routes answer 410 `version_withdrawn`, and every object under it is zero bytes with `dfo-withdrawn` metadata.

The takedown is permanent, so run `smoke-v2` once after each `up` and `seed`. The live slot pass and derived datasets (route 5) are not covered.

## Download links

In production the files routes answer 302 at a V4 URL that `dfo_apis.stores.artifacts.signing.sign_get_url` signs through IAM `signBlob`, which needs Google credentials. With `STORAGE_EMULATOR_HOST` set and `DFO_LOCAL_STACK=1`, `sign_get_url` returns the object's unsigned media link instead, on `STORAGE_EMULATOR_LINK_BASE`, which `local.env` sets to the API's origin, for example `http://127.0.0.1:58083/download/storage/v1/b/dfo-local-working/o/sha256%3A...?alt=media&response-content-type=text%2Fcsv&response-content-disposition=...`. `local_app.py` serves that path: it streams the object from fake-gcs-server under the content type and disposition the link names, as a signed URL's overrides set them. A client that follows redirects only to the API's origin or `storage.googleapis.com` therefore downloads from the local stack unchanged. The rest of the route runs unchanged: the version read, revocation, retention and renewal, and the 302 with `no-store`.

## Environment

`local.env` holds every setting, passed to each `uv run` with `--env-file`. `stack.sh` also exports `GRAPH_RELEASE_URI` and `ORIGIN_CATALOGUE_URI` (absolute `file://` URIs under `runs/local-stack/`) and `PYTHONPATH` at the repository root, because the publisher, the doubles and the seed import from `tests/`.

| Setting                                                            | Value                                                                                                                                                    |
| ------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `DATASET_STORE_*`, `PRESENTATION_STORE_*`                          | Postgres on port 55418; migrator `dfo_local_migrator`, runtime roles `datasets_runtime`, `datasets_worker`, `presentation_runtime` (`postgres-init.sql`) |
| `STORAGE_EMULATOR_HOST`                                            | `http://127.0.0.1:54443`                                                                                                                                 |
| `STORAGE_EMULATOR_LINK_BASE`                                       | `http://127.0.0.1:58083`, the API's origin, which serves download links                                                                                  |
| `DFO_LOCAL_STACK`                                                  | `1`, which lets `dfo_apis.stores.artifacts.signing` hand out the emulator's unsigned links                                                                          |
| `DATASETS_ARTIFACT_BUCKET_WORKING`, `_PINNED`                      | `dfo-local-working`, `dfo-local-pinned`                                                                                                                  |
| `DATASETS_FIRST_PARTY_PRINCIPAL` (publish)                         | `local-publish-principal`                                                                                                                                |
| `DATASETS_PIN_FIRST_PARTY_PRINCIPAL` (pin)                         | `local-pin-principal`                                                                                                                                    |
| `LIVE_REFRESH_PRINCIPAL` (refresh)                                 | `local-refresh-principal`                                                                                                                                |
| `PRESENTATION_SHARE_IMPORT_PRINCIPAL` (share import)               | `local-share-import-principal`                                                                                                                           |
| `VERIFY_PRINCIPAL` (verify)                                        | `local-verify-principal`                                                                                                                                 |
| `DFO_CALLER_PRINCIPAL`                                             | `local-caller-principal`                                                                                                                                 |
| `DFO_CALLER_HMAC_KEY`                                              | `local-caller-hmac-key`                                                                                                                                  |
| `DATASETS_GRAPH_BASE_URL`                                          | `http://127.0.0.1:58083/local-stack/graph/core/api`, `local_app.py`'s `/v2/node` double over the fixture                                                 |
| `DATASETS_SDMX_BASE_URL`, `UN_GRAPH_BASE_URL`, `SEARCH_GRAPH_BASE` | `http://127.0.0.1:9`, which refuses connections                                                                                                          |
| `DFO_PUBLIC_SITE_URL`                                              | `http://127.0.0.1:3000`                                                                                                                                  |

The refresh grant authenticates the protected search-share operations. A caller standing in for the website sends `x-dfo-caller-principal: local-caller-principal` and its client in `x-dfo-caller`.

## Limits

- Search: `local_app.py` leaves it out, because its startup checks the Gemini key with Gemini and reads the live graph. Nothing calls an LLM.
- Graph and Skills surfaces: not mounted.
- Operations: without the `/v2` settings the Datasets surface takes a `NullTaskClient` and no worker runs, so a mint too large to answer in the request refuses when it would enqueue.
- Readings outside the fixture: a mint or definition read of any other StatVar or place finds nothing in the doubles.
- Signed URLs: download links are unsigned, so neither IAM signing nor URL expiry is exercised.
- Cloud SQL connector and IAM database auth: the stores connect over TCP with passwords.
