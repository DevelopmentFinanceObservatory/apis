# Maintainer notes

Internal detail for the ONE Data maintainers of this repository: how the code is laid out, what CI runs, and how a release reaches production. Outside contributors need only [CONTRIBUTING.md](../CONTRIBUTING.md). Deployment wiring (Cloud Run, Workload Identity, migrations, scheduled jobs) is in [deploy/README.md](../deploy/README.md).

## Code layout

The repo is one Python service built into one container image. Each API is its top-level package, and all of them mount through `packages/dfo-data-tools/src/dfo_data_tools/platform/`: the RFC 9457 problem-details envelope, the common code registry, the per-request trace id, and the `Surface` and `create_app` composition root. `dfo_data_tools.platform` depends on no API, so any API can depend on it without pulling in another. `src/dfo_apis/` composes every live surface onto the shared platform app, and its zero-argument `create_app` factory is what the container runs. The repo has no vendored code and no submodules. A sibling repository, `infra`, deploys the image to Cloud Run.

```text
dfo-apis/
├── packages/
│   └── dfo-data-tools/      # uv workspace distribution with shared libraries
│       └── src/
│           ├── assembler/         # Visual template assembly and spec-kit compilation
│           ├── dc_sdmx/           # Standalone read-only SDMX REST client
│           ├── dfo_platform/      # Shared HTTP contracts, RFC 9457 models, and Surface router
│           ├── materialise/       # Frame generator, observation fetcher, and file formatters
│           └── statvar_members/   # Statistical variable hierarchy and member resolution
└── src/
    ├── artifact_store/      # GCS and local file storage client with signed URL generation
    ├── dataset_store/       # PostgreSQL storage layer for datasets state and migrations
    ├── datasets_api/        # FastAPI surface for datasets minting, registration, and snapshots
    ├── dfo_apis/            # Root composition module and application factory (create_app)
    ├── graph_api/           # FastAPI surface for name resolution, node inspection and listing
    ├── presentation_api/    # FastAPI surface for presentation frames and component authoring
    ├── presentation_store/  # PostgreSQL storage layer for presentation components
    ├── search/              # Natural-language resolution pipeline, models, and eval harness
    ├── skills_api/          # FastAPI surface for the published skills catalogue and resources
    └── spec_registry/       # In-memory and persistent interfaces for dataset specifications
```

### Registering a new package

A package under `src/` needs its name added to the root `pyproject.toml`'s `[tool.uv.build-backend]` `module-name` list, or it does not reach the synced venv or the built image. An import that works locally under `uv run` from a source checkout can still be absent from the container. A package under `packages/*/` is a uv workspace member instead, with its `pyproject.toml` and its `module-name` list. Register it in the root `pyproject.toml`'s `[tool.uv.workspace]` members and add it to the root's dependencies. A stale venv that predates a layout change fails on the next import, and `uv sync` (or `just setup`) fixes it.

### Adding an API surface

A surface's `prefix` must live under `/api/`. The platform owns every path outside that namespace for its routes (`/codes/{code}` and FastAPI's generated documentation), and `create_app` refuses a prefix that does not. Give `Surface.codes` the API's codes only, since a view that already includes `dfo_data_tools.platform.wire.codes.PLATFORM_CODE_CATALOGUE` makes `create_app` raise `CodeCollision` on every platform code at once. Where the API's code needs the full registry (building its `Envelope`, for instance), merge the platform's catalogue into the API's view with `merge_catalogues` and keep that merged view out of `Surface.codes`. Once the surface is built, append it to the list `deployed_surfaces` returns in `src/dfo_apis/app.py`. That list is the one place that composes every live API onto the deployed service, and the platform conformance suite reads the same list, so the conformance suite checks the surface against the shared envelope automatically.

A surface's `capability_version` is stamped only on its responses, including routing-generated 404s and 405s under its `prefix`, since those go through the same envelope. The platform stamps its `PLATFORM_CAPABILITY_VERSION` on everything it owns: the `/codes/{code}` refusal for an unknown code, and any request matching no mounted surface's `prefix`. A successful `/codes/{code}` lookup returns a bare `CodeRegistryEntry` body with `code`, `classification`, `definition`, `lifecycle`, `mappings`, `title`, and `detail`, and has no `capability_version` field. It resolves codes present in either `dfo_spec_kit.registry.REGISTRY` or the merged refusal catalogue. Registry-derived fields may be null and `mappings` empty, and `title` and `detail` may be null when the merged catalogue has no entry. Only the refusal goes through the envelope. A surface never sets or reads that token itself.

## Local checks

```bash
just lint           # ruff check and format check
just format         # apply lint fixes and format
just typecheck      # ty
just test           # tests affected by your changes, offline against recorded fixtures
just test-all       # the whole suite, offline
just smoke          # install dfo-data-tools alone from HEAD and check its imports
just workflow-lint  # actionlint and zizmor over .github, at ci.yml's versions
just check          # lint, type check, workflow lint, the full suite, and the smoke check
```

`just smoke` runs `scripts/smoke_package_install.sh`, the script `ci.yml`'s `package-install` job runs. It installs the commit at HEAD, so it warns when the tree has uncommitted changes. `just workflow-lint` needs Docker for the pinned actionlint image and uv for `uvx zizmor`.

`just test` uses [pytest-testmon](https://testmon.org) to run only the tests that execute changed Python code. It runs the whole suite when a non-Python file in the repo or the `dfo-spec-kit` checkout has changed since the last run, since testmon does not see those. The first run takes about 50% longer than `just test-all` while it records coverage, and a run with nothing changed takes a few seconds.

### Identity vectors

`just check` and CI run the normative identity vector tests (`tests/apis/search/models/terms/test_identity_vectors.py`) from the `spec-kit` repository. `just check` and `just test` find a clone at `../dfo-spec-kit` or at the path in `DFO_SPEC_KIT_DIR`. Set `DFO_SPEC_KIT_DIR` in a git worktree because the sibling path resolves relative to that worktree. `just check` requires a checkout and checks its revision against the `dfo-spec-kit` pin in `pyproject.toml`, which CI also uses. `just count-vectors` makes the same check. Set `DFO_SPEC_KIT_ALLOW_UNPINNED=1` to run either command against another spec-kit commit. `just test` and `just test-all` skip the revision check.

### Invariant grids

`tests/apis/search/test_answer_invariants.py` and `tests/apis/search/test_read_plan_grid.py` check the invariants of an answer and of its read plan on every cell of a grid of factors. `just check` and CI run a strength-4 covering array of the cells (`tests/apis/search/support/_grid_cells.py`). `.github/workflows/full-grids.yml` runs every cell (`DFO_FULL_GRIDS=1`, about 8,700 tests) against `dev` each night, and a failed nightly opens the issue "Nightly full grids: failing", or comments on it when it is open. The nightly checks every invariant on every cell except I9, which checks each door against the requests recorded for it in `tests/fixtures/answer_invariants_requests_c669cc874.json` and `tests/fixtures/answer_invariants_requests_uncompared.json`. I9 runs on the covering array's cells alone, and the second file contains those cells' doors alone. A pull request that changes a door's answer on purpose fails I9 with `has no door to be held to`, and re-records the bound in that pull request:

```bash
uv run python -m tests.apis.search.support._answer_invariants_record measure <file>.jsonl
uv run python -m tests.apis.search.support._answer_invariants_record write --branch <file>.jsonl --grow "<the answer that changed>"
```

`measure` runs the covering array, and the preview-off cells I9 runs to bound its preview-on cells. `write` rebuilds `answer_invariants_requests_uncompared.json`. It keeps each record whose door still passes I9 and drops the doors the base record now covers. Use `--grow` with a reason to add a door, omit a recorded door from the measurement, change a door's answer, or exceed the recorded request count or depth. On an unchanged tree, `write` runs without `--grow` and rewrites no record.

### Changing what the clients read

`tests/apis/contract/test_client_contract.py` checks the app against the client contract spec-kit
ships as `dfo-spec-kit-client-contract`. Each recorded scenario's requests and responses must
validate against the app's OpenAPI document, every required member `strict-fields.json` lists
must stay required and non-nullable, every enum value it lists must stay admitted, and every
problem code a response includes must stay registered on its route at its status. When the test
fails for a wire change you intend, commit the change, record the contract against your branch's
local app with spec-kit's `tools/capture_client_contract.py`
(`openapi --dfo-apis <checkout>`, then `record --base-url http://127.0.0.1:8083/api`), open the
spec-kit PR, and cut a spec-kit release. Move every spec-kit pin to that release's commit in
the same dfo-apis PR as the change: the two in the root `pyproject.toml`, the five in
`packages/dfo-data-tools/pyproject.toml`, and the three in
`packages/dfo-analysis-engine/pyproject.toml`. A change that keeps
the shape and alters behaviour passes this test, and the sdk's scheduled end-to-end run catches
it after merge.

### Reading the dev graph locally

`just dev`, `just sdmx-live`, and the scripts read the dev Data Commons service on Cloud Run (`SEARCH_GRAPH_BASE`), which admits callers with the `roles/run.invoker` role. `dfo_data_tools.platform.cloud_run_auth` sends an ID token to every `*.run.app` host and raises `CloudRunAuthError` when it has none. Your user credentials cannot mint one, so sign in as a service account you may impersonate, which mints and refreshes tokens:

```bash
gcloud auth application-default login --impersonate-service-account=<service account>
```

You need `roles/iam.serviceAccountTokenCreator` on the service account, and the account needs `roles/run.invoker` on the service.

### SDMX live tests

`tests/data_tools/datacommons/sdmx/` runs offline against recorded wire fixtures. `test_live.py` calls a real Data Commons deployment and is skipped unless `DFO_SDMX_LIVE_BASE` is set.

```bash
export SEARCH_GRAPH_TOKEN=<the x-graph-token shared secret>
just sdmx-live
```

The service needs an ID token, as in [Reading the dev graph locally](#reading-the-dev-graph-locally). The recipe points at the same graph as `just dev` (`SEARCH_GRAPH_BASE`) and appends the Data Commons service's `/core/api` prefix, because `SdmxClient` appends its `/sdmx/v3/...` paths to the API root. It sets `DFO_SDMX_LIVE_REQUIRED=1`, so a missing base fails the run instead of skipping it. Two tests pass when the deployment serves the SDMX routes and returns observations for `Count_Person` in `country/USA`. A failure on an empty result means the deployment authenticated but served an empty graph. An `SdmxUnexpectedResponseShapeError` means the request was challenged before it reached the mixer, so the token is missing or wrong.

`.github/workflows/sdmx-live.yml` runs the same suite on pull requests touching `packages/dfo-data-tools/src/dfo_data_tools/datacommons/sdmx/`, `packages/dfo-data-tools/src/dfo_data_tools/platform/cloud_run_auth.py`, or `tests/data_tools/datacommons/sdmx/` once they are out of draft, and on a weekday schedule.

### Database migrations

Apply pending forward migrations against local or Cloud SQL PostgreSQL databases (see [deploy/postgres.md](../deploy/postgres.md)):

```bash
just migrate                # dataset_store migrations (datasets database)
just migrate-presentation   # presentation_store migrations (presentation database)
just dataset-store-smoke    # smoke test dataset_store connectivity
```

## Evaluation harness

The Search API evaluation scores the engine's answers to a set of cases. Each case is a query, the door it enters by, and the answer it must get, written as one YAML entry. A check reads a running app's response for one aspect of that answer.

- `corpus/*.yaml` contains the cases, one file per source, each with the status the answer may return and what it must include.
- `corpus/families/` contains the measure families the cases name.
- `src/search/eval/checks/` contains the checks, such as `disposition`, `measure`, `entities`, `structural`, and `groundedness`.
- `scripts/eval_paired.py` posts each case to `/api/search/resolve` over HTTP and scores the responses.
- `src/search/eval/corpus_dataset.py` contains the eligible cases as one Pydantic Evals dataset, which single mode and the nightly run, and `src/search/eval/run_record.py` turns a run into a [`dfo-evals`](https://github.com/DevelopmentFinanceObservatory/evals) run record.

`corpus/README.md` describes the case format. Scoring needs a running app and live credentials (see `.env.example`).

A run record contains one trial per case, with every check's verdict, scored by the derived `answer` check and tagged with its case file, the case's tags as `axis:value`, its `intent:` and a derived `answerability:`, as `corpus/README.md` documents. The trial is single mode's modal sample, or the nightly's first sample. A case whose scored sample failed on infrastructure, or whose `answer` is not a definite failure and lost a read of the graph or coverage, records an infra fault, which the results page leaves out of its scores; a definite `answer` failure stays a finding. Langfuse still scores every case the nightly pushes, so a run that failed on infrastructure shows there as a failed `task_outcome` and `answer`.

```bash
just corpus-check                                  # validate cases, list those that cannot gate
just eval-app 8100                                 # serve an app with the eval profile (no response cache, no LLM memo)
just eval-run http://127.0.0.1:8100 --file crs     # score eligible cases; or --case <id>, repeatable
just eval-run http://127.0.0.1:8100 --records runs  # also write a dfo-evals run record under runs/apis-search/
just eval-paired http://127.0.0.1:8100 http://127.0.0.1:8101 <base-sha>   # head against base
```

### The paired gate

A change under `src/search/` is scored by the eval gate. The gate runs the `core` cases in `corpus/*.yaml`, plus every case the pull request adds, changes, or makes eligible, including a case whose `known_failure` it drops a check from, on two running apps, head (the pull request's merge commit) and base (its first parent), and compares them check by check. Each case takes one sample at head, and the rest of its `--samples` (three in all by default) when a check outside its `known_failure` did not pass, other than one lost to infrastructure, or passed only because no sample reached it, or when a check in its `known_failure` passed, which is reported fixed only if it passes on every sample. A case the verdict needs base for takes `--samples` there, and a candidate regression one more sample on each side in a confirm round. A case that sets `repeat` takes at least `repeat` samples in each of those batches, so with the default `--samples` a `repeat: 5` case takes five at head, ten when it needs a second batch, five at base and five on each side of the confirm round. A check that passes on any head sample passes. A check that passes on no head sample is a finding to review when:

- the case is new, its expectation changed, or it was ineligible at base.
- the case's `known_failure` dropped the check.
- the check passes on every base sample and again in a confirm round (a regression).
- the check is `structural`.

A check that fails at base too is reported as pre-existing and is no finding. A base sample that stayed degraded after its retries (the app reported a degraded leg or a timeout) is a partial answer. Its failure still shows the base fails, but its pass is no baseline: a check whose base samples all pass, or whose confirm base sample passes, with one of those passes degraded, is reported as `base_inconclusive`, which counts as an infrastructure failure. A base sample that passes `disposition` or `answer` while the same sample fails `measure`, `entities` or `provenance` answered the right status on the wrong indicator or places. When every base sample that reached the check is such a pass, wrong on each part the head failed, a head that stops giving that answer is reported as `wrong_answer_at_base`. One base sample right in content keeps the verdict a regression. `wrong_answer_at_base` is no finding, and the summary lists each one beside the base sample's content failure. The sample's content verdicts decide, including a content check in the case's `known_failure`. A check named in a case's `known_failure` is reported and is no finding, and the report marks it fixed when every head sample passes it. `known_failure` includes the issue that tracks the fault, so a case that exposes an engine fault stays in the corpus with its correct expectation. The summary lists every case the pull request deleted, made ineligible, gave a new `known_failure` or moved out of the core tier, so a reviewer sees each silenced check.

`.github/workflows/eval-gate.yml` evaluates pull requests that touch `src/`, `packages/`, `corpus/`, the eval scripts, `uv.lock`, or `pyproject.toml`. It runs by itself on a non-draft pull request into `main` when it is opened, reopened, marked ready for review, or pushed to, so a change merged into `dev` after a release pull request opens is judged before it reaches `main`. A pull request into `dev` runs it only when asked. To evaluate a pull request into `dev` or a draft, add the `run-eval` label: `.github/workflows/eval-request.yml` removes the label and dispatches the eval on the pull request's head branch, and adding the label again asks for another run. A pull request's run covers the `core` cases plus every case the pull request adds, changes or makes eligible, and the scheduled run in `eval-nightly.yml` covers every case. The `run-eval-full` label runs every eligible case on the pull request. The workflow stages the deployed coverage and catalogue artefacts with `scripts/stage_eval_data.py`, serves both apps with the eval profile (`just eval-app`), runs `scripts/eval_paired.py`, uploads the report and every response as an artefact, and posts the summary. The driver exits 0 with nothing to review, 1 with findings to review, and 3 on infrastructure failure. The gate is advisory: the comment job posts one sticky comment with the findings and the paired change in the `answer` rate, and the reviewer decides whether a regression is acceptable. The `Eval gate` verdict passes when the eval judged the pull request, exit 0 or 1, and fails only when it could not judge it: an exit 3, a missing code, a failed shard, or no eval when one was expected. No label overrides the verdict. A run that judges the pull request (0 or 1) uploads an `eval-judged-<scope>-<head sha>-<base sha>` artefact, kept 30 days. A later run for the same head and base finds it and skips the eval: a `core` run accepts a `core` or `full` record, and a `full` run accepts only a `full` one. The `Eval gate` check passes with a notice naming the earlier run, and the comment stays as it was. To run the eval anyway, dispatch it with `force`: `gh workflow run eval-gate.yml --ref <head branch> -f pr=<number> -f force=true`, adding `-f scope=full` for every case. Making the job a required status check is a branch-protection setting, configured per branch in the repository settings.

The eval jobs need repository secrets, so they skip on pull requests from forks and on drafts.

A push to `dev` that touches `corpus/` syncs the cases to Langfuse, one dataset per case file, and writes only the items Langfuse lacks or contains differently. The sync and the nightly need `LANGFUSE_PROJECT_ID`, the project the keys must name. `.github/workflows/eval-nightly.yml` scores the first sample of each case against the deployed `dfo-dev` service (`repeat` samples for a case that sets it), taking more samples of a case as described below, writes a `dfo-evals` run record, pushes it to Langfuse as one experiment per case file, and copies it to the eval runs bucket under `apis-search/<run id>/`. On Sunday at 04:17 UTC it runs every eligible case, the full run, and never skips. Monday to Saturday at 04:17 UTC it runs the core cases, and only when the data `dfo-dev` serves has changed since the last run that judged (exit 0 or 1), of either tier. It reads the commit `dfo-dev` serves (its `x-dfo-commit` header), the graph release id and origin catalogue build id their pointers name, the ones `dfo-dev` serves (`data_builds` on `GET /api/graph/capabilities`), and the commit of the eval code, through `scripts/eval_nightly_fingerprint.py`. The served ids, not the pointers, are the release and catalogue the run compares and saves: each instance swaps to a new pointer only after a request reaches it, so a build counts as judged once `dfo-dev` serves it. A served id it cannot pin to one value, when no read reports an id or instances disagree, keeps the last judged id with a warning, or, with none saved, takes the pointer's; while that lasts the core run skips and the full run judges. The core run goes ahead when the release or catalogue id differs from the saved one, when nothing names one, or when no fingerprint was saved. A scheduled core day runs every eligible case instead when the saved fingerprint records no full run judged in the last 7 UTC days, so a Sunday run that failed, timed out or never fired is made up the next day. A full run counts as judged when it exits 0 or 1, even with checks lost to infrastructure. A rerun picks its tier again, so a rerun of a made-up full run is a core run, which may skip: to repeat a run, dispatch it. A code change alone does not start it: nearly every day changes code the service imports, so the Sunday full run judges code, and the eval gate judges a pull request. Nor do changes the service cannot report: a model or threshold that Terraform sets, or data in the base and UN Data Commons, wait for the Sunday run. A dispatched run takes the tier it names, `full` by default, and never skips; a skipped run's summary names the earlier run. Each run's summary and run record give its tier, the posts of every sample that returned an answer, later samples included, and the LLM tokens the responses reported, both lower bounds on its cost: a sample lost to infrastructure does not keep a count, and the service leaves second samples and thinking tokens out of `diagnostics.llm_usage`. With `EVAL_NIGHTLY_ALERT` on, each tier opens a separate issue. Each tier keeps a separate pass-rate trend, which restarts whenever a case in the tier changes, so at the corpus's weekly churn it rarely fills its 14-run window. The dfo-evals results page headlines the latest run, whichever tier ran, so its rates move with the tier.

The bucket contains the raw nightly records. If the upload exhausts its retries, dispatch the nightly again from `dev`.

On `dev` the nightly posts every case with `response_options.skip_cache`, so the service answers each case as a first-time query and a cached answer cannot hide a change. The service allows it only for API-key callers and the service accounts listed in its `SEARCH_SKIP_CACHE_SERVICE_ACCOUNTS` setting. On `dev` the nightly authenticates as the nightly account, whose email is the repository secret `EVAL_NIGHTLY_SA`. It has the eval reader's read and invoker grants and mints ID tokens as itself, and its workload identity binding admits only `eval-nightly.yml` on `dev`, so a pull request job cannot borrow its cache bypass. The `dfo-dev` service must list that account, and only that account. Until it does, the nightly on `dev` crashes with exit 2.

A dispatch from any other branch authenticates as the eval reader (`EVAL_WIF_SA`) and passes `--no-skip-cache`, so its posts read the service's caches. Its summary header shows `skip_cache: false`, and it uploads no run record. `scripts/eval_compare_runs.py` refuses to compare it with a `dev` nightly.

Roll it out in this order:

1. Merge and apply infra#319, which creates the account and lists it in `search_skip_cache_service_accounts`. First confirm the dev service has no `allUsers` or `allAuthenticatedUsers` invoker binding. The engine trusts the token's `email` claim only because Cloud Run IAM checked the token first.
1. Set the repository secret `EVAL_NIGHTLY_SA` to the `apis_eval_nightly_service_account_email` output.
1. Merge, and wait for deploy-dev of the merge commit to finish: a dispatch the old image answers is refused `skip_cache` and crashes (exit 2).
1. Dispatch a full run from `dev` and check its summary header shows `skip_cache: true`, and that it finished well inside the job's 60-minute timeout. Its posts are uncached and a failing case takes up to two more samples, so it runs longer than the cached single-sample runs before it.

Do not set `SEARCH_SKIP_CACHE_SERVICE_ACCOUNTS` on the service by hand: Terraform owns the service's environment and the next apply overwrites it.

A case whose first sample fails or does not reach a check outside its `known_failure`, or passes a check in it, takes up to two more samples. Thirty-five minutes after the eval starts no case starts more samples, to keep a slow night inside the job's 60-minute timeout. A case that started them in the minutes before then still takes them. A case that earns them later is judged on its first round, so a check that failed there is an unmarked failure; the summary lists the case under "Not resampled", and the manifest counts such cases (`extensions_cut`), which `scripts/eval_compare_runs.py` refuses. A first round that overruns the timeout without any extra samples still times out. Only a check that fails on every sample is an unmarked failure. A check that passes on some samples and fails on others is unstable: the summary lists it with the number of samples `answer` passed, and the record's `stability` check fails. A known failure that passes on every sample is listed under "Fixed known failures" with its issue: remove it from the case's `known_failure`. When fewer than three samples read the check, the summary says it is not yet confirmed; wait for a nightly that confirms it. It does not change the exit code. The nightly does not judge `agreement`, which compares a run's samples; the PR gate scores it. The record keeps the first sample as trial 1, and its manifest lists the sampling policy, whether the posts skipped the app's caches (`skip_cache`), the graph release, the origin catalogue's build id and the eval code's commit (`GITHUB_SHA` in CI, else the checkout's `HEAD`, marked `+dirty` when tracked files differ from it). The summary opens with the app's revision, the eval commit, `skip_cache`, the graph release and the origin catalogue. The results page compares each run with the one before whatever their `skip_cache` or eval commit, so the change it shows for the first nightly after cache-skipping or a scoring-rule change comes from that switch, not the app. After a corpus change it compares only the cases scored on unchanged inputs and notes the change.

`scripts/eval_compare_runs.py RUN_A RUN_B` compares two run records, as run directories or `gs://` paths in the eval runs bucket. It reports how often each check flipped between them, and which cases moved, for example from pass to unstable. Two nightlies of one deployed revision on one graph release and origin catalogue measure the eval's noise. The script refuses records whose tiers, revisions, graph releases, origin catalogues, `skip_cache` settings, eval commits or corpora differ, since a change to the checks moves verdicts while the deployed revision and the corpus stay the same.

Scheduled nightlies rarely share an eval commit and a deployed revision, so for an A/A pair dispatch the nightly twice back to back from `dev` with `workflow_dispatch`, both with the same `tier`. The `eval-langfuse` concurrency group queues the second run behind the first. Then compare the two records. For two runs separated only by commits that leave the eval code unchanged, `--allow-eval-change` accepts their different eval commits.

Alerting is off unless the repository variable `EVAL_NIGHTLY_ALERT` is `true`. With it off, the nightly logs a warning on exit 1 (an unmarked failure) or exit 3 (infrastructure) and the job passes, so a green nightly means only that it did not crash. With it on, exit 1 opens the issue "Nightly Search eval (<tier> run): unmarked failures", one per tier, or updates its body when it is open, and fails the job, and exit 3 fails the job. A crash (exit 2) fails the job either way. Set the variable to `true` once the known-failure markers point at live issues (#769), so that an unmarked failure is a new one.

## CI workflows

GitHub Actions validate pull requests and pushes to `dev`. The main CI runs when a draft pull request is marked ready for review. The Prose workflow checks draft pull requests too. A push to `main` runs no CI, since `main` only moves to a commit `dev` has already tested. The jobs that need repository secrets skip on pull requests from forks.

- `.github/workflows/ci.yml` runs `lint` (`ruff check`, `ruff format --check`, `ty check`), `pytest` with identity vectors in eight `test-shard` jobs with `test` as their fan-in, the install checks, `docker` (builds the image and starts it read-only), and `workflow-lint` (actionlint and zizmor, offline, at the versions pinned in `ci.yml`, over `.github`). Its `ci` job passes only when every job it needs passed, or skipped on a record that the tree already passed. It needs every job except `record-passed-tree`, so it is the one check the branch rulesets need to require.
- `.github/workflows/full-grids.yml` runs the invariant grids over every cell each night and opens an issue when they fail. See [Invariant grids](#invariant-grids).
- `.github/workflows/eval-gate.yml` scores the eval cases on the head and base builds of a pull request, split by case id across parallel shard jobs, and posts the regressions, failing new cases and structural failures as a PR comment. It fails only when the eval could not judge the pull request.
- `.github/workflows/sdmx-live.yml` validates `dfo_data_tools.datacommons.sdmx` client operations against active Data Commons Cloud Run endpoints.
- `.github/workflows/migrations.yml` runs database migrations and live tests against PostgreSQL service containers.
- `.github/workflows/bundle-round-trip.yml` validates Frictionless data package export and R consumption.
- `.github/workflows/deploy-dev.yml` deploys to dev after each successful CI run on `dev`.
- `.github/workflows/deploy-prod.yml` deploys to production on a push to `main`.
- `.github/workflows/deploy.yml` contains the build, migrate, and deploy steps both callers share. See [deploy/README.md](../deploy/README.md).

Every third-party action is pinned by commit SHA with its release in a trailing comment, every `setup-uv` step installs the uv version the Dockerfile copies in (`tests/ci/test_uv_version.py` checks this), and the PostgreSQL service images are pinned by multi-arch index digest. `.github/dependabot.yml` opens weekly updates, after a seven-day cooldown, for the actions, the uv lock, and the Dockerfile's base images. It leaves the service image digests alone, so refresh those by hand from `docker buildx imagetools inspect postgres:18`. The actionlint image digest and zizmor release that `workflow-lint` runs, written in both `ci.yml` and the justfile (`tests/ci/test_ci_workflow.py` checks that the two copies match), and the actionlint release in `.pre-commit-config.yaml` are refreshed by hand too. A Dependabot security update to a release younger than seven days fails to lock under pyproject.toml's `exclude-newer` gate until the package gets the `exclude-newer-package` entry the comment beside the gate describes.

## Container build

The application builds as a multi-stage Docker image with a uv-managed Python runtime.

```bash
just build   # linux/amd64 image from the justfile
just run     # run the container locally with .env configuration
```

Or build directly with Docker:

```bash
docker build -t dfo-apis .
docker run -p 8080:8080 -e GEMINI_API_KEY=<key> dfo-apis
```

The search binder defaults to Jev, so the app refuses to start without `TYPESAFE_API_KEY`. Pass `-e TYPESAFE_API_KEY=<key>`, or `-e SEARCH_BINDER=gemini` to bind on Gemini alone.

## Branches and releases

Two branches map to two environments, and work flows up from `dev` to `main`.

- `dev` is the default branch. Feature branches merge here, and it deploys to `dfo-dev`.
- `main` is production. It is protected, tagged, and moved only by a pull request from `dev`. Every commit on `main` is deployable.

After a pull request merges, `dev` deploys to `dfo-dev`. Validate the change against the live graph there.

To release to production:

1. Confirm the `dev` commit you want is deployed and validated on `dfo-dev`.
1. Open a pull request from `dev` into `main`. CI runs on it, and one approval is required.
1. Merge it. The push to `main` runs `.github/workflows/deploy-prod.yml`, which deploys to the `production` environment through the same steps as dev. The job waits for approval from a member of the `release` team in that environment.

## Building and deploying images by hand

```bash
just deploy                    # dev image:  dfo-dev-<sha>
just DEPLOY_ENV=prod deploy    # prod image: dfo-prod-<sha>
```

`deploy` builds an immutable `dfo-<tier>-<sha>` image. A prod cut refuses a dirty tree, so the image is always reproducible from a committed sha. `deploy` does not push, so the image stays local. `.github/workflows/deploy-dev.yml` runs after each `dev` CI run succeeds, then resolves `dev`'s current tip, checks that tip's CI status when it differs from the triggering commit, and builds, pushes, and updates Cloud Run only when the tip's commit differs from the commit the service is already running. [deploy/README.md](../deploy/README.md) lists the variables and secrets it needs.
