# scripts/

Reference for every script in this directory: what it does, how to run it, and what runs it. Each script's module docstring has the full contract. This page is the index.

## `bench_datasets.py`

Benches a deployed Datasets API over two recorded definitions, q1 (a walked family read subject-only) and q3 (an index family read role-bearing): cold and warm mints, cold and warm definition GETs, a snapshot read, 20 concurrent warm GETs, and 3 then 6 concurrent cold mints. It writes p50 and p95 latency and the counts each response's `Server-Timing` header carries (`db_transactions`, `sign_blob_calls`, `permit_wait_ms`, `sdmx_requests`, `graph_requests`) to a JSON report.

```bash
uv run --extra datasets python scripts/bench_datasets.py --out bench-datasets.json
uv run --extra datasets python scripts/bench_datasets.py --base-url <url> --samples 5 --seed 7
```

Needs no credentials for the dev service. Every run mints new versions on the target.

Run by `.github/workflows/datasets-bench.yml` on `workflow_dispatch`, which uploads the report.

## `bundle_round_trip.R`

Round-trips a generated Data Package v2 bundle through the R `frictionless` package, checking the dual v1/v2 profile the package publishes.

```bash
Rscript scripts/bundle_round_trip.R <path-to-bundle-directory>
```

Needs the `frictionless` R package (`install.packages("frictionless")`).

Run by `.github/workflows/bundle-round-trip.yml` on a ready (non-draft) PR touching `packages/dfo-data-tools/src/dfo_data_tools/materialise/**`, this script, or `generate_sample_bundle.py`. Runnable by hand against any bundle `dfo_data_tools.materialise.download.bundle.assemble_bundle` produces.

## `eval_corpus.py`

Loads `corpus/*.yaml` with the families in `corpus/families/`, checks them, and prints each case that cannot gate with its reasons. `check` fails on a schema error, a duplicate id, an unknown family, a `why` over 200 characters, or a `known_failure` naming an unknown check. `schema` prints the JSON schema of a case file, generated from `search.eval.cases.Case`.

```bash
uv run python scripts/eval_corpus.py check     # validate the corpus
uv run python scripts/eval_corpus.py schema    # print the case JSON schema
```

No live credentials needed.

Run by `just corpus-check` / `just corpus-schema`, and by the `corpus-check` pre-commit hook on a commit touching `corpus/`.

## `eval_paired.py`

Posts each eligible case to a running Search app's `/api/search/resolve`, scores every response with the checks in `search.eval.checks`, and applies the paired gate rule from `search.eval.gate`. Paired mode (`--head-url`, `--base-url`, `--base-ref`) runs head and base apps, reads the base corpus from `git show <base-ref>:corpus/...`, and re-runs at base only the cases whose verdict needs it. Single mode (`--single-url`) scores one app and prints every check that did not pass, per case. Both modes write a JSON report (`--report`), a Markdown summary (`--summary`), and every response (`--responses`) on request.

```bash
uv run python scripts/eval_paired.py --single-url http://127.0.0.1:8100 --file crs
uv run python scripts/eval_paired.py --head-url http://127.0.0.1:8100 \
    --base-url http://127.0.0.1:8101 --base-ref <sha> --report report.json --summary summary.md
```

Scoring reads the graph, SDMX and the graph release's coverage view, so the environment needs the graph settings the apps use and `GRAPH_RELEASE_URI`. `--api-version 2` scores `/v2/search/resolve` instead. It also needs `RECORDS_PRINCIPAL` to read a dataset's members and, in paired mode, `BASE_GRAPH_RELEASE_URI`, the release the base app's answers are scored under. Exit code 0 means nothing to review, 1 findings to review (a regression, a failing new or changed case, or a structural failure), 2 a setup error, 3 an infrastructure failure. The gate is advisory: on a pull request, exit 1 posts the findings and blocks no merge.

Run by `just eval-paired` and `just eval-run`, and by `.github/workflows/eval-gate.yml` on pull requests. The nightly eval (`.github/workflows/eval-nightly.yml`) runs `python -m search.eval.sync --nightly`.

## `eval_role_direction.py`

Scores a flow-direction scanner against the frozen cases in `corpus/direction/role_direction_cases.yaml`.

```bash
uv run python scripts/eval_role_direction.py \
    --scanner corpus.direction.role_text_pinned:detect_directions
```

No live credentials needed.

By hand, when comparing a candidate flow-direction scanner against the frozen baseline scanner (`corpus/direction/role_text_pinned.py`).

## `export_graph_entities.py`

Regenerates `dfo_data_tools.indexes.entity_resolution`'s committed graph-derived region data: the resolvekit region-to-dcid mapping (`region_ids.json`) and the place types (`place_types.json`). The organisations and DAC aggregates the resolver names come from the served graph release's `entities` part (`dfo_data_tools.indexes.entity_resolution.pack.entities`).

```bash
uv run --env-file .env python scripts/export_graph_entities.py regions \
    --out packages/dfo-data-tools/src/dfo_data_tools/indexes/entity_resolution/data/region_ids.json
uv run --env-file .env python scripts/export_graph_entities.py place-types \
    --out packages/dfo-data-tools/src/dfo_data_tools/indexes/entity_resolution/data/place_types.json
```

Needs `SEARCH_GRAPH_BASE`.

By hand, when the resolvekit region mapping or the graph's place classes change.

## `generate_sample_bundle.py`

Generates a small, deterministic Data Package v2 bundle directory for `bundle_round_trip.R` to validate.

```bash
uv run python scripts/generate_sample_bundle.py <output-directory>
```

No live credentials needed.

Run by `.github/workflows/bundle-round-trip.yml`, same trigger as `bundle_round_trip.R`.

## `harvest_llm_fixtures.py`

Extends `tests/fixtures/llm_responses.json` by replaying the engine offline against the frozen graph fixtures, calling the live LLM only for prompts the offline suite cannot answer yet.

The offline suite includes `tests/eval/test_corpus_offline.py`, which runs every corpus case, so one harvest covers the corpus keys too. A test that fails for any reason other than a missing fixture stops the harvest before any LLM call. A module that fails to import stops it too, and so does a run that reports fewer tests than it collected, as when xdist shuts down after too many worker crashes.

The offline suite runs under pytest-xdist on `--workers` processes (default `auto`). It runs serially when `SEARCH_RECORD_REQUESTS`, `SEARCH_RECORD_SCENARIOS` or `SEARCH_RECORD_BASELINE_DEPTH` is 1, because those recording modes fail under xdist.

```bash
uv run python scripts/harvest_llm_fixtures.py
uv run python scripts/harvest_llm_fixtures.py --max-passes 5
uv run python scripts/harvest_llm_fixtures.py --workers 4
```

Needs `GEMINI_API_KEY`.

By hand, when the offline suite reports a FakeLLM fixture miss.

## `identity_assemble.py`

Joins the part files of the services' stores into the snapshot `identity_pilot.py` rehearses, with the taxonomy and aliases packaged in this checkout. It refuses parts whose counts differ from their lines, that leave a source uncounted or a column unsearched, or that name different releases. `--accept-ungranted STORE.COLUMN` passes a column a collector had no grant to read. `dfo_apis.maintenance.identity_parts` defines the part format.

```bash
uv run python -m scripts.identity_assemble apis.jsonl ai.jsonl website.jsonl --out snapshot.json
```

No live credentials needed. Keep the parts and the snapshot in a private workspace.

By hand, ahead of an identity rehearsal (`deploy/README.md`, "Identity map").

## `intake_sheet.py`

Parses a golden-submission spreadsheet CSV export into a staging YAML shaped like `corpus/*.yaml`.

```bash
uv run python scripts/intake_sheet.py parse <csv> --out corpus/staging/<name>.yaml
```

No live credentials needed.

By hand, when a new batch of goldens arrives from the intake spreadsheet, ahead of a maintainer reviewing and promoting them into `corpus/*.yaml`.

## `local-stack/stack.sh`

Runs dfo-apis locally with no Google Cloud: Postgres 18 and fake-gcs-server in Docker, both stores migrated, and the Datasets and Presentation surfaces on `http://127.0.0.1:58083`. `seed` mints four readings from `local-stack/fixtures/readings.json` through the mint door, and `smoke` checks each one's versions, manifest, observations and download links over HTTP.

```bash
just local-stack up
just local-stack seed
just local-stack smoke
just local-stack down
```

Needs Docker, `uv` and `curl`. `local-stack/README.md` lists the settings it uses and what it leaves out.

Run by hand. `tests/scripts/test_local_stack_seed.py` mints the same readings over in-memory stores in the default suite.

## `measure_corpus_latency.py`

Runs every case whose `why` states a timing claim through the live engine `--runs` times each and reports which ones exceed the claimed deadline.

```bash
GRAPH_RELEASE_URI=gs://dfo-dev-graph-release-dev-fin-observatory/ \
    uv run --env-file .env --extra engine --extra eval python scripts/measure_corpus_latency.py
```

Needs `GEMINI_API_KEY` and `GRAPH_RELEASE_URI` (the engine serves the code index and coverage from the bound graph release, and this script runs outside pytest, so there is no conftest to publish one), with Google credentials that can read a `gs://` release. No Langfuse credentials.

By hand, when re-checking the corpus's timing claims against a live deployment.

## `measure_house_move_nouls.py`

Measures the `split|P` and `narrow|P` questions the house move asks, of each slot the elected shape keys by and the house rule's dataset's shape lacks, against the labels in `tests/fixtures/house_move_labels.yaml`. `run` posts each labelled case to the app in process and appends one JSON line per case: the answer, the settled slots and series, each bind's menu and election, each `house_dataset_seat` line, and the size of each candidate pool derivation reads. `--arm plain` runs the Jev route with no move slots, `--arm base --src` runs a base export, an arm starting with `g` runs the Gemini route asking Gemini Decision 1, and `--arm gplain` runs the Gemini route with no decision model, where a move that needs a question keeps the elected table. `report` prints the Jev answers' agreement with the labels at the 0.3 and 0.7 cuts with the margin, the drift against the noise between two `plain` runs, and the pool sizes against base; `gemini-report` prints the same for the decision model's answers, the seats whose verdict contradicts the case's `expect` label as false allows and false refusals, and the call's time, tokens and cost.

```bash
uv run --no-sync python scripts/measure_house_move_nouls.py run --arm nouls --run 1 --out runs/house-move
uv run --no-sync python scripts/measure_house_move_nouls.py run --arm gemini --run 1 --out runs/house-move
uv run --no-sync python scripts/measure_house_move_nouls.py report --out runs/house-move
uv run --no-sync python scripts/measure_house_move_nouls.py gemini-report --out runs/house-move
```

Needs the Jev and Gemini keys and the dev graph settings, with `SEARCH_BINDER=jev` and `SEARCH_JEV_TRAFFIC_PCT=100`. A run appends to its file and skips the cases already in it, so `--limit` runs it in chunks.

By hand, to measure the questions that decide the move (`phase_rank_bind._move_verdict`) against their labels on both routes.
## `measure_fold_rss.py`

Measures the resident memory of groupby folds from a stored canonical frame against the bytes the byte ledger grants them (`pricing.stored_render_charge`): each fold alone, then two at once under reservations the ledger admits together. The frame keeps one group a row on its first axis. With `--groups G` its StatVars also carry a `crsFlow` code the groupby sums away, so the render writes about `G` groups; `--alone` skips the pair. `--variant facet` folds a frame with one group summed to an estimated total, `--variant absent` one whose fold refuses a missing member, and `--variant order` one whose rows leave grain order, which the fold of codes (`dfo_data_tools.materialise.output.groupby_codes.collapse_codes`) sums as the plain frame; a fold that ends otherwise stops the run. Prints one JSON line with each fold's rows, groups, grant and peak above idle, the pair's summed grant and joint peak, and the fold's share a row each peak implies, beside `ARROW_FOLD_BYTES_PER_ROW` and `ARROW_FOLD_BYTES_PER_GROUP`.

```bash
MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 uv run python scripts/measure_fold_rss.py --rows 488979
MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 uv run python scripts/measure_fold_rss.py --rows 700000 --rows 352793
MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 uv run python scripts/measure_fold_rss.py --rows 2000000 --groups 100 --alone
MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 uv run python scripts/measure_fold_rss.py --variant facet --rows 300000 --alone
```

No live credentials needed. Figures that price the ledger come from Linux in the Dockerfile's base image with its allocator settings; macOS ignores them.

By hand, when `ARROW_FOLD_BYTES_PER_ROW`, `ARROW_FOLD_BYTES_PER_GROUP` or the fold changes. `tests/scripts/test_measure_fold_rss.py` runs it at 20,000 rows to keep it working, and checks each variant's frame ends as its variant names.

## `measure_writer_rss.py`

Measures `dfo_data_tools.materialise.output.formats`' three streaming writers' peak RSS against synthetic CRS-shaped frames.

```bash
uv run python scripts/measure_writer_rss.py
uv run python scripts/measure_writer_rss.py --out /tmp/writer-rss.json
```

No live credentials needed.

By hand. `docs/datasets-sync-ceiling.md` cites this script as the method behind its writer-memory numbers; re-run it when the streaming writers change.

## `probe_ledger_admission.py`

Posts six outside mints of definitions a deployed Datasets API holds no head for, then a Studio mint as a vouched `conversation:` caller, and reports each mint's status, refusal constraint, `served_from`, latency and `Server-Timing` counts. With the byte ledger at its defaults, four outside mints are seated, two are refused, and the Studio mint builds with `permit_wait_ms` near 0. Run it against dev before a deploy as the control and after it.

```bash
DFO_CALLER_PRINCIPAL=... uv run --extra datasets python scripts/probe_ledger_admission.py --out probe-ledger.json
```

Needs `DFO_CALLER_PRINCIPAL` and a Cloud Run ID token (`DFO_APIS_ID_TOKEN`) or a local `gcloud run services proxy`. Refuses any host other than a `dfo-dev-` service or localhost. Every run mints seven new versions on the target.

Run by hand only.

## `record_origin_catalogue_fixture.py`

Writes `tests/fixtures/origin_catalogue/`, the sample origin catalogue build the docker job in `ci.yml` mounts into its read-only container. The directory holds a format root's contents: `current.json` and `versions/`.

```bash
uv run python scripts/record_origin_catalogue_fixture.py
```

No credentials needed; the build is `tests.data_tools.indexes.origin_catalogue.support.sample_tables()` with the UN tables of `sample_un_mirror()`.

With `--eval-from`, it replaces `tests/fixtures/origin_catalogue_eval/` with the build a local catalogue root publishes, once the loader accepts that build under the services' memory budget:

```bash
uv run python scripts/record_origin_catalogue_fixture.py --eval-from /tmp/catalogue-eval
```

By hand, when `tests/data_tools/indexes/origin_catalogue/serving/test_fixture.py` reports that a committed build stopped loading or matching, as after a change to `dfo_data_tools.indexes.origin_catalogue.tables.schema.CATALOGUE_FORMAT_VERSION`. The eval build comes from `python -m dfo_data_tools.indexes.origin_catalogue.build.job --local-dir` (see `tests/fixtures/origin_catalogue_eval/README.md`).

## `series_prices.py`

Writes `packages/dfo-data-tools/src/dfo_data_tools/indexes/origin_catalogue/tables/data/series_prices.toml`: the currency and the prices of the amounts of money whose variables do not state them in the graph, the collection whose base year each shares, the places whose series in constant local currency have no one base year, the places that share a currency with the first year in which each used it, and the publisher's name of each series whose name in the graph states another base year. It reads the titles in one origin catalogue build, the World Bank's own list of its World Development Indicators, the packaged taxonomy, and the served values of every country, for which it needs `SEARCH_GRAPH_BASE` and `SEARCH_GRAPH_TOKEN`, as the script below does.

```bash
uv run --env-file .env python scripts/series_prices.py <catalogue build directory> <World Bank list>
```

At each graph release, run the check. It compares the served values of every series at constant prices with its pair at current prices in every country, and fails where the series of one collection no longer share a base year, as after the World Bank rebases some of them. In local currency it fails where a place that the file does not list has no one base year, and where a listed one has: write the file again and read the difference. A place has no one base year where no year is proven, where two series or more share another year, or where more than two are 1% or further from their pair in the base year. It also fails where the graph no longer gives a series listed as misnamed the name listed for it: write the file again, and the entry goes. It fails too where a place shares a currency from another year than the file has, as after one more country adopts the euro. The World Bank converts a place's amounts from before that year at one fixed rate, so `/v2` adds up and ranks amounts in a shared currency from that year on. The figures listed as wrong under `[[known_wrong]]` are kept by hand, and the check compares each with the World Bank's API: it names those within 3% of it, whose entries you take out, and it fails where the World Bank does not answer.

```bash
uv run --env-file .env python scripts/series_prices.py --check
```

Write the file again when `tests/apis/stores/specs/test_series_prices.py` names a series without prices, and read the difference before committing it.

## `record_per_n_units.py`

Records every unit whose ref or label reads as a value per N of something, from the three unit classes on the dev graph and the UN System Data Commons, to `tests/fixtures/per_n_units.json`. `tests/data_tools/indexes/unit_words/test_per_n_units.py` holds each one to the unit registry, so a new unit needs a registry row or a named exclusion. Needs `SEARCH_GRAPH_BASE`. `SEARCH_GRAPH_TOKEN`, when set, goes as the `x-graph-token` header, and a `*.run.app` base also takes a Cloud Run ID token from Application Default Credentials, so run `gcloud auth application-default login` first. The UN System Data Commons needs neither.

```bash
uv run --env-file .env python scripts/record_per_n_units.py
```

## `record_rate_tables.py`

Records one whole rate or deflator table for `dfo_data_tools.materialise.rates.rate_tables`, in the wire shapes `dfo_data_tools.datacommons.sdmx.client.SdmxClient` parses: the `/availability` body listing the StatVar's `observationAbout` entities, the `/data` SDMX-CSV body for all of them, and the table provenance's `lastDataRefreshDate`.

```bash
uv run --env-file .env python scripts/record_rate_tables.py \
    --stat-var ExchangeRate_CurrencyUnit_ConversionRecipeDAC \
    --provenance-id provenance/ONEConversionTablesDAC
```

Needs `SEARCH_GRAPH_BASE` (`SEARCH_GRAPH_TOKEN` forwarded when set).

By hand, any time the source refreshes, to keep the recorded fixture current.

## `sentence_golden.py`

Trims a sentence panel run into the golden `tests/apis/search/render/test_sentence_golden.py` reads: each query's parts with the Spec fields the renderer reads and the sentence plans it recorded, gzipped to `tests/fixtures/sentence_panel/<slice>.jsonl.gz`. It prints each query whose envelope sentence changed against the golden it replaces.

```bash
uv run python scripts/sentence_golden.py runs/sentence-panel
```

Needs `GRAPH_RELEASE_URI` set to a published graph release, whose measure index it reads (`get_measure_index`), with Google credentials that can read a `gs://` release. It reads the `raw-*.jsonl` files a sentence panel run wrote.

Run by `just sentence-golden <run directory>`, by hand, after a change to the renderer's output. Record a panel run from the branch, trim it, and review the printed sentences.

## `sentence_panel/run.py`

Sends the sentence panel (182 queries in `scripts/sentence_panel/queries/{crs,mls,ids,weo}.yaml`) to the deployed Search resolver and digests the sentences it returns. `scripts/sentence_panel/rubric.md` is the rubric for scoring a run.

```bash
uv run python scripts/sentence_panel/run.py                       # whole panel, about five minutes
uv run python scripts/sentence_panel/run.py crs ids               # named slices
uv run python scripts/sentence_panel/run.py --redigest            # rebuild digests from saved raw files
```

Reads the live dev deployment (`--base` overrides the URL); no credentials needed. Writes `raw-<slice>.jsonl`, `digest-<slice>.jsonl` and `digest-<slice>.md` to `--out` (default `runs/sentence-panel`). Exits non-zero when a queries file is empty or every query in a slice fails at transport level.

Run by `just sentence-panel`. Runnable by hand.

## `smoke_package_install.sh`

Installs the `dfo-data-tools` workspace member alone, as a git dependency pinned to the commit at HEAD with a subdirectory, the way external consumers install it. A bare install into a fresh environment must carry none of the surface, formats, sdmx, generation or storage dependencies, must import `dfo_data_tools.assembler`, `dfo_data_tools.platform` and `dfo_spec_kit.registry`, and must fail to import `dfo_data_tools.platform.web.app`, `dfo_data_tools.materialise`, `dfo_data_tools.datacommons.sdmx` and `dfo_data_tools.materialise.output.formats`. A second environment with the `sdmx` extra must import `dfo_data_tools.materialise`, `dfo_data_tools.datacommons.sdmx` and `dfo_data_tools.datacommons.graph`.

```bash
scripts/smoke_package_install.sh
```

Needs uv and network access to the package index. It installs the commit at HEAD and warns when the tree has uncommitted changes, which the check leaves out. The environments live in a temporary directory that the script removes on exit.

Run by `.github/workflows/ci.yml`'s `package-install` job and `just smoke`, which `just check` runs.

## `stage_eval_data.py`

Stages the deployed graph release and origin catalogue for the eval apps, and rebuilds the release's DFO layer in each tree. For the head and base trees it asks `dfo_data_tools.release.format.FORMAT` for the release format and copies the release that format's deployed pointer names, with its manifest and parts, so a base and a head on different formats each find their pointer. It also asks `dfo_data_tools.indexes.origin_catalogue.tables.schema.FORMAT_ROOT` for the format root, reads each distinct root's current pointer from the deployed bucket and downloads that one version into a local root. Each tree then runs head's `graph_release/rebuild.py`, copied outside both checkouts and run as a script in that tree's own environment. It writes a release beside the staged one with the deployed platform parts hard-linked and the declarations, code index and base parties that tree's DFO code builds, so a base that predates the rebuild module still rebuilds. Each tree reads its base parties from the graph at `DATASETS_GRAPH_BASE_URL`, with `DATASETS_GRAPH_TOKEN` if set, as the release builder does, so a tree that reads other arcs for its base parties builds its code index from its own read. It prints `GRAPH_RELEASE_URI` (head's rebuilt release), `BASE_GRAPH_RELEASE_URI` (base's) and `ORIGIN_CATALOGUE_URI` as `file://` URIs.

```bash
uv run python scripts/stage_eval_data.py --head <head-checkout> --base <base-checkout> \
    --dest staged --release-uri gs://<release bucket>/ --catalogue-uri gs://<catalogue bucket>/
```

Needs read access to the deployed release and catalogue buckets and to the graph, and `DATASETS_GRAPH_BASE_URL` set (exit 2 otherwise). Exits 3 when a root or a release format is missing from the bucket, when the graph cannot answer either tree's base parties, or when the base tree cannot rebuild the DFO layer, and 4 when the head tree cannot for any other reason.

Run by `.github/workflows/eval-gate.yml` before the apps start.

## `stage_origin_catalogue_fixture.py`

Links a committed origin catalogue build (`tests/fixtures/origin_catalogue/` or `tests/fixtures/origin_catalogue_eval/`) into a root directory under the name `dfo_data_tools.indexes.origin_catalogue.tables.schema.FORMAT_ROOT` carries, and prints the `ORIGIN_CATALOGUE_URI` that reads it.

```bash
export ORIGIN_CATALOGUE_URI="$(uv run python scripts/stage_origin_catalogue_fixture.py \
    tests/fixtures/origin_catalogue_eval /tmp/catalogue-eval-root)"
```

No credentials needed.

By hand, to serve or score against a committed build. `tests/data_tools/indexes/origin_catalogue/serving/test_fixture.py` and `record_origin_catalogue_fixture.py` call its `stage_fixture`.

## `survey_unresolved_arcs.py`

Surveys how often a dcid-less (`ProvisionalNode`) arc target actually occurs on `StatisticalVariable` nodes in the live graph.

```bash
uv run --env-file .env python scripts/survey_unresolved_arcs.py
uv run --env-file .env python scripts/survey_unresolved_arcs.py --skip-reverse
```

Needs `SEARCH_GRAPH_BASE` (defaults to dfo-dev); no `GEMINI_API_KEY` needed.

By hand, when auditing how representative the offline fixture snapshot's unresolved-arc rate is of the live graph.

## `v2_answer_cost.sql`

Reads the last 7 days of `v2_request` lines and returns, by day, the speed, model calls, tokens, cache hits and cost of `/v2/search/resolve` answers. `model_cost_micros` prices each call by the table in `dfo_apis.v2.limits.prices`. A call whose tokens no reply counted is charged its full reservation, and `with_uncounted_calls` says how many answers have one.

```bash
bq query --project_id="$PROJECT_ID" --use_legacy_sql=false < scripts/v2_answer_cost.sql
```

Needs read access to the project's linked log dataset, `dfo_logs`, whose log sink must admit `v2_request`.

## `v1_wire_gate.py`

Proves the v1 wire is unchanged at default settings, apart from those `v1_wire_gate_data/env` sets, between a base tree and a head tree: the static wire (OpenAPI, routes including hidden ones and the worker app, middleware order, code registries, every settings model at the gate environment) and offline replays of recorded Search, Datasets, Presentation and Graph requests. It fails on any difference that `v1_wire_gate_data/differences.json` does not name with both values.

```bash
python3 scripts/v1_wire_gate.py <base-tree> <head-tree>
python3 scripts/v1_wire_gate.py record <base-tree> <leg> --credentials .env
```

Each tree needs its own synced `.venv`. The database legs need a Postgres and a `fake-gcs-server` on loopback, named by `V1_WIRE_GATE_PG_HOST`, `V1_WIRE_GATE_PG_PORT`, `V1_WIRE_GATE_PG_PASSWORD` and `V1_WIRE_GATE_GCS_HOST`. Start the emulator with `-scheme http -public-host 127.0.0.1:<mapped port>`, since its download redirects point at that host and the probe reads artefacts from it.

`record` reads `GEMINI_API_KEY`, `SEARCH_GRAPH_BASE`, `SEARCH_GRAPH_TOKEN` and `TYPESAFE_API_KEY` from the credentials file into the probe process only, keeps the machine's gcloud configuration for Application Default Credentials and sets `GOOGLE_CLOUD_PROJECT=dev-fin-observatory`. It reads the deployed graph at `SEARCH_GRAPH_BASE` with an ID token minted from those credentials, stored as `graph.offline.invalid`, and the UN System Data Commons at `unsd-datacommons.gcp.un-icc.cloud`. It sends model requests to Gemini at `generativelanguage.googleapis.com` and to Jev at `api.typesafe.ai`. Storage is the local emulator, which is never recorded. The committed recordings hold about 3,460 graph reads, 256 UN System reads, 12 Gemini requests and 17 Jev requests; the Search leg makes almost all of them (2,320 graph, 254 UN System, 9 Gemini and all 17 Jev). `record` writes `v1_wire_gate_data/recordings/<leg>.json.gz`, or `graph.json.gz` for the Catalogue leg, which shares the Graph leg's recording and adds the reads that file lacks, on the pinned day in `recordings/DAY`, names the base commit it ran on, and refuses a recording that carries a credential. After the leg, `record` lists the `<-subClassOf` subjects of every class the recorded subclass listings find, in batches of 12, until no new class appears. The Graph schema build stops listing a range's subclasses once the classes it has found pass 500, and how many it lists first depends on answer timing, so a replay may ask for any class in those closures, in any grouping; a replay answers a one-page `/v2/node` read node by node from every recorded answer. On the Graph and Search legs the pass adds about 110 graph reads each, through the same ID token, and the recorded listings cover 2,135 classes. It fails, and writes nothing, when a listing answers other than 200, is paged, or leaves out a class it names. A replay answers only the requests in the recording, so once the merge base moves past a change to what Search or Graph read upstream, those legs fail with replay misses until someone with the credentials runs `record` on the new base.

State that only a v2 write can create, such as a withdrawn component, is the subject of the compatibility check (`component_withdrawals_present`), not of this gate.

The gate runs Search with its facet cache off (`SEARCH_OBS_CACHE_SIZE=0` in `v1_wire_gate_data/env`). With the cache on, `observation_facets_batch` leaves out the pairs of variable and place that parallel reads have stored by then, so the same code sends different requests from one run to the next. With it off, each read sends every variable its caller asks for, and a graph observation request must match a recorded one on its exact body. Some of the recorded reads were built from answers already in the recording. Production runs with the cache on, so the gate passes a change that makes a v1 answer wrong only when a facet comes from the cache, and a change to the default of `SearchSettings.obs_cache_size`. The tests of the graph client cover the cache.

The Datasets leg sets `DATASETS_ALLOW_LEDGER_PAST_MEMORY=1`, so that its worker starts on a host with no container memory limit. The gate therefore passes a change to that setting's default. Its request for a queued build stores the dataset of two places first, so no row compares a build of two places that answers at once.

Every v1 operation in the base's routes table, hidden routes included, needs a base answer with a 2xx status from that operation's own route, or an entry in `v1_wire_gate_data/uncovered.json` with a reason and `reached_by`: `misses` when only non-2xx answers reach it, `nothing` otherwise. `uncovered.json` lists 8 of the 99 v1 operations: the seven routes that refuse a malformed Datasets subject id, whose 404 the gate compares, and `GET /openapi.json`, whose document the gate compares on its own. The Catalogue leg answers the Graph requests that need a loaded origin catalogue: it binds the sample build in `tests/fixtures/origin_catalogue`. The Datasets leg prices any build that names two or more places over the inline budget, so its two-place build shows how a queued build answers and says nothing about which builds Datasets queues. A `then` step may name values of the row's first answer by JSON pointer in its path, headers, body and seed fields. A `fetch` step reads a file: it compares the route's own status and headers, the redirect's target, the `response-*` fields of a signed URL, which set the headers the storage answers with, the content type and SHA-256 of the bytes, and the SHA-256 of each member of a ZIP file. It leaves out the rest of the signed URL's query, so a change to the signature or its lifetime does not show, and the `date`, `content-length` and `server-timing` headers. The gate replaces the random component id a row's first answer creates with `cmp_created` throughout the row, so an answer that names another card shows. The list only shrinks: the gate fails when it lists an operation the corpus covers, misses an uncovered one, or adds one the base tree's list lacks. When the base tree has no list, `--ratchet-list <file>` names one to compare against. The CI job passes a pull request's target branch list when that branch holds one, so a pull request into `v2` ratchets against `v2`'s list while its merge base with dev predates the gate. A push to `v2` compares with the same merge base and has no target branch, so it does not ratchet. The gate fails before any leg runs when that file is missing, is not JSON, or holds no `operations` object. A route that takes every method counts as one operation, `* /path`. A settings model only the head has fails the gate unless `differences.json` names it, and its defaults go to the job summary. Each value-only mask carries a `shape`, a regular expression both values must match in full, and the gate refuses a mask without one. The shape of a time the application writes names the day in `recordings/DAY`, or the day 30 days later for `held_until`, and the day after each, for a run that crosses midnight UTC. The database writes the other masked times from its own clock, so their shapes take any date. Each leg's replayed upstream reads are compared between the trees by what they read. A batched read, one listing `dcids` in its query or body, marks each dcid it reads, keyed by that dcid and the read's other parameters in sorted order, so one more dcid read shows and regrouping the same dcids changes nothing. A mark holds no count, because one tree reads a dcid once or twice depending on how concurrent callers batch it. Any other request, such as a model call, counts once per send of its exact body, so a repeated call shows. One-page `/v2/node` reads are left out, because the Graph schema build reads a timing-dependent set of nodes. With those reads out of the count, a head that sends extra one-page `/v2/node` reads passes as long as the recording answers each node and property it asks for: the gate shows that v1's graph node answers are unchanged, and says nothing about which nodes it reads. `V1_WIRE_GATE_REPLAY_JITTER=<integer seed>` delays each replayed answer by a seeded draw of 0 to 5 ms, which makes concurrent callers group their reads differently; it is off by default. Probe answers do not follow redirects. The gate prints, and writes to the CI job summary, each of its own inputs the head changes: its code and tests, the environment file, the sample origin catalogue, every mask, `differences.json` entry and `uncovered.json` entry added, removed or changed, corpus rows removed or changed, and replaced recordings. The gate's scripts, data and tests are under the repository's code owner. It refuses a tree whose root holds a `.env` file, since the search config loads that file on import.

The `v1-wire-gate` CI job runs it against the merge base with dev, on a pull request and on a push to `v2`. A push to dev runs it against dev's tip before the push, and fails, naming the reason, when that push created the branch or its old tip is no ancestor of the new one. It notes when the base and head trees are identical. A strict entry whose head value the base already holds has landed: the gate warns to remove it, and for an answer's status also to set that corpus row's `expect` to the head status. By hand, run `record` on the base tree after a change to what a leg reads upstream. When the head legitimately sends a new upstream request with the v1 wire unchanged, run `record` on the head tree too: it merges the head's new exchanges into the same recording.

## `warm_resolvekit_cache.py`

Converts every bundled and BYOD resolvekit pack from WAL journal mode to rollback-journal mode, so the read-only Cloud Run filesystem can open them at cold start.

```bash
python scripts/warm_resolvekit_cache.py
```

No live credentials needed.

Run by `Dockerfile` (`RUN /app/.venv/bin/python scripts/warm_resolvekit_cache.py`), during every image build.
