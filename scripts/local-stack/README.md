# Local stack

One command runs dfo-apis on your machine with no Google Cloud: Postgres 18 and fake-gcs-server in Docker, both stores migrated, and dfo-apis serving the Datasets and Presentation surfaces on `http://127.0.0.1:58083`. A seed mints five readings through the mint door, and a smoke script checks each one over HTTP.

```bash
just local-stack up      # containers, migrations, release and catalogue, dfo-apis
just local-stack seed    # mint the five readings
just local-stack smoke   # check them over HTTP
just local-stack smoke-v2  # check the /v2 data path
just local-stack down    # stop dfo-apis, remove the containers and runs/local-stack/
```

`just local-stack status` prints what is running. Each command runs `scripts/local-stack/stack.sh`, which needs Docker, `uv` and `curl`.

## Start

`up` starts the two containers of `compose.yaml` (project `dfo-local-stack`), creates the buckets `dfo-local-working` and `dfo-local-pinned` on the emulator, and runs `python -m dfo_apis.stores.database.migrate up` and `python -m dfo_apis.presentation.store.migrate up`. It then publishes the graph release and origin catalogue the test suite uses under `runs/local-stack/` (`publish_inputs.py`), with the catalogue's base table naming the fixture's population variable `Total population` where the test sample holds it empty. Last, it starts uvicorn on `local_app:create_app` in the background. It returns once `/api/datasets/healthz` answers 200. The server log is `runs/local-stack/server.log`.

| Service         | Address                  |
| --------------- | ------------------------ |
| dfo-apis        | `http://127.0.0.1:58083` |
| Postgres 18     | `127.0.0.1:55418`        |
| fake-gcs-server | `http://127.0.0.1:54443` |

The containers keep no volume, so `down` discards every row and object, and the next `up` starts empty.

## Seed

`seed` posts each reading in `fixtures/readings.json` to `POST /api/datasets`, a reading of one StatVar as a `statvar_set` mint with its scope and the CRS reading as the Spec its identity names, and writes the spec ids and content versions to `runs/local-stack/seeded.json`. Minting is idempotent, so a second `seed` answers the same versions and stores nothing new.

| Reading                                                                      | Spec id                                 | Content version                       |
| ---------------------------------------------------------------------------- | --------------------------------------- | ------------------------------------- |
| ODA from Germany to Kenya, Ghana and Nigeria, 2018 to 2023                   | `spec_7f535e528a2a527aa54b316d4eccbb6e` | `cv_46e66114368dacdffa282c61ee456e0f` |
| ODA to Ethiopia from Germany, France, the UK, Japan and the US, 2018 to 2023 | `spec_cb70dde0fb3dc8f98022695a24ccbb77` | `cv_b440fa3d3b8bcaf1641e93bfb26dd79a` |
| Kenya population, 2015 to 2024                                               | `spec_429926a07022f78c65e0379e8004ae6d` | `cv_3f610869372f93965119e3c0221847f6` |
| Kenya GNI (PPP), 2015 to 2024                                                | `spec_fb3e3180bb4bac8acb968f3b6fccc6dd` | `cv_96556e3d3e312acb219d633392cd1d05` |
| CRS grants from Germany to Kenya for purposes 15220 and 72040, as sector budget support and core NGO support, 2020 to 2023 | `spec_c84e9ccbd374842c4f88fdf8216216a2` | `cv_4c2ce22679fa649d83e77b64964a5ff8` |

The ODA readings use `Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal` under `provenance/OECDDAC2A` in current US dollars. The Kenya readings use `Count_Person` and `Amount_EconomicActivity_GrossNationalIncome_PurchasingPowerParity` under the World Development Indicators. The CRS reading holds four `Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_*_Nominal` StatVars under `provenance/OECDCreditorReportingSystem`, two purposes (civilian peace-building, 15220, and emergency food assistance, 72040) each as two cooperation modalities. Their rows and arcs come from the recorded code index the stack's release serves (`tests/fixtures/code_index/index.json.gz`), so the purpose decodes to `stat_var_crsPurpose` and a sum keeping it is summable. Each StatVar's arcs are the dev graph's, copied from `tests/fixtures/graph_nodes.json`. The values and facet ids are synthesised at realistic magnitudes, because no recorded fixture holds these series' points. A change to `fixtures/readings.json` changes the content versions above.

dfo-apis reads its graph, SDMX endpoint and coverage index from doubles that `upstream.py` builds over the same fixture, and admits every provenance through a fake origin catalogue. The mint and observations doors therefore read the fixture as they would read the live graph. The Presentation surface builds its own graph client over HTTP, so `local_app.py` answers its `/v2/node` reads from the same fixture at `/local-stack/graph`, and a card names the fixture's places, variables and sources. `tests/scripts/test_local_stack_seed.py` mints each reading over in-memory stores in the default suite, so a mint change that breaks the fixture fails there.

## Smoke

`smoke` checks each seeded reading:

- `GET /api/datasets/{spec_id}/versions` lists its content version.
- `GET /api/datasets/{spec_id}/{content_version}` answers its manifest with artifacts.
- `GET .../observations` answers every fixture series with the fixture's points.
- Each artifact's `files/{digest}` link answers 302, and the bytes at the location hash to the digest.

It ends with `analysis_step` in `smoke.py`, which divides the German ODA reading by Kenya's population through `POST /api/datasets/analysis`, pairing the recipient with the place. It reads the derived frame's manifest and Parquet file at `/api/datasets/derived/{ops}/{ocv}` and checks the six Kenya rows against the fixture's quotients, and reads the bare derived root under `latest`, which answers the same `ops_` and `ocv_`. It then makes a table card of the frame from the release's minimal table intent, checks that the card's description names the sources the two roots credit and then the roots, in the ref's order, makes a stat card and prints its title, series label and unit, and makes a live share of the card, checks the share's page, embed and data URLs and its `shw_` write token, replaces the share with the token, sends a wrong token for a 403 `write_token_invalid`, deletes the share, and deletes it again with the token for a second 204. Last it imports a share of the card under a fresh id through `PUT /api/presentation/shares/{id}/import`, checks that the live-refresh principal is refused 403 `share_import_not_permitted`, that the import principal gets 201 and then 200 on a re-run, and that the token whose digest the import sent replaces the share.

`breakdown_step` then checks the CRS reading's coded, summable purpose axis. An aggregate by recipient reads the root summed over its four StatVars (`stat_vars_summed`) and totals the fixture's points. An aggregate by recipient and `crsPurpose` keeps `stat_var_crsPurpose`, whose cells are code dcids. A filter naming purpose 72040 by its label, its publisher code and its dcid computes one frame. A filter by `GBS`, which two purposes hold, refuses 422 `breakdown_label_ambiguous` with both as candidates. Last, it ages the summed version's artifact locations past retention through `psql` in the Postgres container, posts the aggregate again for a 200, and checks that the version's stored frame was stored again under the next renewal, `<digest>#r1` on a fresh stack.

## Smoke v2

`smoke-v2` restarts only dfo-apis with `DFO_V2_MOUNT_DATASETS`, `DFO_V2_MOUNT_JOBS`, `DFO_V2_MOUNT_SERVICE`, `DFO_V2_KEEPING`, `DFO_V2_LIVE_SLOT_PASS`, `DFO_V2_DEFINITION_ROWS`, `DFO_V2_MOUNT_COMPONENTS`, `DFO_V2_COMPONENT_WRITES` and `DFO_V2_ANSWER_SHARES` set to `1`, runs `smoke_v2.py`, and restarts dfo-apis with the defaults. `DFO_V2_IDENTITY` stays off in the mixed stack. With any of these on, `local_app.py` mounts `/v2` over the Datasets surface and takes an `InProcessTaskClient` (`in_process_tasks.py`), which runs each enqueued file and pass job in the server's process through the worker's job runners, two seconds after the enqueue.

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

A grant goes in the `x-dfo-principal` header. A caller without the pin grant is named from the rightmost `X-Forwarded-For` entry, which Cloud Run appends in production, so a direct local call sends one itself:

```bash
curl -X POST http://127.0.0.1:58083/api/datasets/$SPEC/$CV/pin \
  -H 'content-type: application/json' -H 'X-Forwarded-For: 127.0.0.1' \
  -d '{"artifact_digest": "sha256:..."}'
```

A caller standing in for the website sends `x-dfo-caller-principal: local-caller-principal` and its client in `x-dfo-caller`.

## Limits

- Search: `local_app.py` leaves it out, because its startup checks the Gemini key with Gemini and reads the live graph. Nothing calls an LLM.
- Graph and Skills surfaces: not mounted.
- Operations: without the `/v2` settings the Datasets surface takes a `NullTaskClient` and no worker runs, so a mint too large to answer in the request refuses when it would enqueue.
- Readings outside the fixture: a mint or definition read of any other StatVar or place finds nothing in the doubles.
- Signed URLs: download links are unsigned, so neither IAM signing nor URL expiry is exercised.
- Cloud SQL connector and IAM database auth: the stores connect over TCP with passwords.
