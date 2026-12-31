# scripts/

Reference for every script in this directory: what it does, how to run it, and what runs it. Each script's module docstring has the full contract. This page is the index.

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

Posts each eligible case to a running Search app's `/v2/search/resolve`, scores every response with the checks in `search.eval.checks`, and applies the paired gate rule from `search.eval.gate`. Paired mode (`--head-url`, `--base-url`, `--base-ref`) runs head and base apps, reads the base corpus from `git show <base-ref>:corpus/...`, and re-runs at base only the cases whose verdict needs it. Single mode (`--single-url`) scores one app and prints every check that did not pass, per case. Both modes write a JSON report (`--report`), a Markdown summary (`--summary`), and every response (`--responses`) on request.

```bash
uv run python scripts/eval_paired.py --single-url http://127.0.0.1:8100 --test-accounts --file crs
uv run python scripts/eval_paired.py --head-url http://127.0.0.1:8100 \
    --base-url http://127.0.0.1:8101 --base-ref <sha> --test-accounts --report report.json --summary summary.md
```

Scoring reads the graph, SDMX and the graph release's coverage view, so the environment needs the graph settings the apps use and `GRAPH_RELEASE_URI`. In paired mode it also needs `BASE_GRAPH_RELEASE_URI`, the release the base app's answers are scored under. Pass `--test-accounts` when every target is an app that `scripts/eval_v2_app.py` started: the script then reads a dataset's members and asks every question as the test accounts of `tests/service_accounts.py`. A target that answers 401 or 403 stops the run as a setup error. The script also sends the secrets in `RECORDS_PRINCIPAL` and `DATASETS_FIRST_PARTY_PRINCIPAL` for a base build that reads those. Exit code 0 means nothing to review, 1 findings to review (a regression, a failing new or changed case, or a structural failure), 2 a setup error, 3 an infrastructure failure. The gate is advisory: on a pull request, exit 1 posts the findings and blocks no merge.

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

Runs dfo-apis locally with no Google Cloud: Postgres 18 and fake-gcs-server in Docker, both stores migrated, and the Datasets and Presentation surfaces on `http://127.0.0.1:58083`. `seed` registers the five definitions of `local-stack/fixtures/readings.json` through `POST /v2/datasets`, and `smoke-v2` checks the `/v2` data path over HTTP.

```bash
just local-stack up
just local-stack seed
just local-stack smoke-v2
just local-stack down
```

Needs Docker, `uv` and `curl`. `local-stack/README.md` lists the settings it uses and what it leaves out.

Run by hand. `tests/scripts/test_local_stack_v2.py` tests its scripts in the default suite.

## `local_v2_env.sh`

Exports the settings a local app needs to serve `/v2`: the route mounts, the graph roots, and a dataset store that defaults to the Postgres of `just local-stack up`. A name the environment or `.env` sets keeps its value, a real store included, and the script prints the store the app writes to.

Sourced by `just dev` and `just eval-app`.

## `measure_corpus_latency.py`

Runs every case whose `why` states a timing claim through the live engine `--runs` times each and reports which ones exceed the claimed deadline.

```bash
GRAPH_RELEASE_URI=gs://dfo-dev-graph-release-dev-fin-observatory/ \
    uv run --env-file .env --extra engine --extra eval python scripts/measure_corpus_latency.py
```

Needs `GEMINI_API_KEY` and `GRAPH_RELEASE_URI` (the engine serves the code index and coverage from the bound graph release, and this script runs outside pytest, so there is no conftest to publish one), with Google credentials that can read a `gs://` release. No Langfuse credentials.

By hand, when re-checking the corpus's timing claims against a live deployment.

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

## `correction_rates.sql`

Counts how often each correction of a question's reading fired in the last 30 days of `/v2/search/resolve`, by who read the question, from the `corrections`, `reader` and `fallback_reason` fields of the `v2_request` lines. A name is that of a step in `src/search/engine/entry/corrections.py`, of another caller of `correction_tally.note_corrected`, or `fallback: ` and why the parser's reading was not used. A correction of a reader's mistake that no real question needs is one to delete, after a look at its unit tests. That does not hold for `list_caps`, which keeps a part within the limits of a request. `tests/apis/search/test_reader_closure.py` has the counts over the recorded readings.

```bash
bq query --project_id="$PROJECT_ID" --use_legacy_sql=false < scripts/correction_rates.sql
```

Needs read access to the project's linked log dataset, `dfo_logs`, whose log sink must admit `v2_request`.

## `warm_resolvekit_cache.py`

Converts every bundled and BYOD resolvekit pack from WAL journal mode to rollback-journal mode, so the read-only Cloud Run filesystem can open them at cold start.

```bash
python scripts/warm_resolvekit_cache.py
```

No live credentials needed.

Run by `Dockerfile` (`RUN /app/.venv/bin/python scripts/warm_resolvekit_cache.py`), during every image build.
