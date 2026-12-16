Architecture

GitHub Actions builds the `dfo-apis` container image and updates the active revision on Google Cloud Run. Service provisioning, VPC connectivity, scaling parameters, Cloud SQL instances, IAM bindings, and environment configurations are managed in the `infra` repository via Terraform.

## Overview

`apis` builds container artifacts and manages revision swaps. `infra` provisions cloud resources and infrastructure state.

```
+-------------------------------------------------------------+
|                             apis                            |
|                                                             |
|  +---------------------+        +------------------------+  |
|  |  deploy.yml         |------->| Artifact Registry      |  |
|  |  (GitHub Actions)   | Build  | dfo-apis:<commit-sha>  |  |
|  +----------+----------+        +-----------+------------+  |
+-------------|-------------------------------|---------------+
              | OIDC Auth (WIF)               |
              v                               v Revision Update
+-------------------------------------------------------------+
|                            infra                            |
|                                                             |
|  +-------------------------------------------------------+  |
|  | Cloud Run Service (SERVICE_APIS)                      |  |
|  | - Ignores container image changes in Terraform        |  |
|  | - Service accounts, scaling, env vars, secrets        |  |
|  +---------------------------+---------------------------+  |
|                              | Direct / Connector           |
|                              v                              |
|  +-------------------------------------------------------+  |
|  | Cloud SQL Postgres (dfo-dev-platform-postgres)        |  |
|  | - datasets database (managed via dataset_store)       |  |
|  | - presentation database (managed via presentation_store)|
|  +-------------------------------------------------------+  |
+-------------------------------------------------------------+
```

Related guides:

- [deploy/postgres.md](postgres.md) covers database connectivity, IAM authentication, migrator roles, and schema migrations.
- [deploy/graph.md](graph.md) covers Graph API surface mounting, DCP authentication, and ResolveKit SQLite cache composition.
- [deploy/graph-release.md](graph-release.md) covers the graph release every serving process serves from: its layout, the builder job, its deploy check, and the rollback floor.
- [deploy/origin-catalogue.md](origin-catalogue.md) covers the origin catalogue: its layout, the job that builds it, its refusals, and the deploy-order dependency the services have on it.
- [deploy/search-catalogue.md](search-catalogue.md) covers the search catalogue: its layout, the job that builds and checks it, its events, and how `GET /api/search/catalogue` reads it.

## Dev parser replay

`scripts/replay_parser_experiment.py` runs a paired comparison through the normal `/api/search/resolve` door of a tagged, no-traffic `dfo-dev-apis` revision. Each input runs once through each of three arms, back to back, in a deterministic random order: `flash-lite` (`gemini-3.5-flash-lite`), `ministral` (`ministral-3b-2512`) and `mistral-small` (`mistral-small-2603`). Both Mistral arms use the same extraction instruction. After five consecutive arms fail without an HTTP status, such as a refused connection when the proxy dies, the runner stops sending, keeps the finished results and exits non-zero. The runner records an opaque request ID for Cloud Logging joins, the HTTP status and problem code, the accepted arm header, time to the first interpretation event, time to the `response` event, the terminal event, response status, spec IDs, and a narrow structured interpretation summary. Treat results as private data because interpretation fields can repeat words from the input. Compare arms on `response_ms`, the time to the `response` event. `done_ms` also holds the wait for the served extraction's agreement, up to `SEARCH_LLM_SECOND_SAMPLE_SETTLE_S` after its first sample was read. The application cache is bypassed for every replay request. Provider prefix caching stays on and is measured.

The replay revision needs these dev-only settings:

| Setting                         | Value                                                                        |
| ------------------------------- | ---------------------------------------------------------------------------- |
| `SEARCH_PARSER_REPLAY_ENABLED`  | `true`                                                                       |
| `SEARCH_PARSER_REPLAY_REVISION` | The revision's name, `dfo-dev-apis-` followed by its suffix                  |
| `SEARCH_PARSER_REPLAY_KEY`      | The `dfo-dev-parser-replay-key` secret, also exported locally under the name |
| `MISTRAL_API_KEY`               | The `dfo-dev-mistral-api-key` secret                                         |

A revision's settings cannot change after it is created. An update creates a new revision with a generated name, which the gate then refuses. Create the revision and its settings in one command, from the image the current dev revision runs:

```bash
IMAGE=$(gcloud run services describe dfo-dev-apis --region northamerica-northeast1 \
  --format='value(spec.template.spec.containers[0].image)')
gcloud run deploy dfo-dev-apis --region northamerica-northeast1 \
  --image "$IMAGE" --no-traffic --tag parser-replay --revision-suffix parser-replay-01 \
  --update-env-vars SEARCH_PARSER_REPLAY_ENABLED=true,SEARCH_PARSER_REPLAY_REVISION=dfo-dev-apis-parser-replay-01 \
  --update-secrets MISTRAL_API_KEY=dfo-dev-mistral-api-key:latest,SEARCH_PARSER_REPLAY_KEY=dfo-dev-parser-replay-key:latest
```

The gate checks `K_SERVICE` and `K_REVISION`, which Cloud Run sets, against `dfo-dev-apis` and `SEARCH_PARSER_REPLAY_REVISION`. `--no-traffic` pins dev's traffic to the revision serving before the deploy, by name, so dev keeps serving the same image. A later dev revision inherits the settings but has another name, so it refuses replay requests. An infra apply that resets the service's traffic drops the tag. Re-add it with `gcloud run services update-traffic dfo-dev-apis --update-tags parser-replay=dfo-dev-apis-parser-replay-01 --region northamerica-northeast1`.

The runner accepts JSONL or a JSON array with `id`, `query`, and optional `expected` fields. Keep input files outside source control. `--write-synthetic` writes labelled synthetic cases:

```bash
uv run --extra engine --extra eval --extra datasets --extra graph \
  python scripts/replay_parser_experiment.py \
  --write-synthetic /private/tmp/dfo-parser-synthetic.jsonl
```

The runner accepts only `http` loopback URLs. Open a proxy to the tagged revision in one terminal. The proxy keeps the credentials fresh for the whole run.

```bash
gcloud run services proxy dfo-dev-apis --tag parser-replay \
  --region northamerica-northeast1 --port 8080
```

Run the replay in another terminal.

```bash
export SEARCH_PARSER_REPLAY_KEY=...
uv run --extra engine --extra eval --extra datasets --extra graph \
  python scripts/replay_parser_experiment.py \
  --url http://127.0.0.1:8080 \
  --cases /private/path/cases.jsonl \
  --output /private/path/results.jsonl \
  --concurrency 3
```

`--concurrency` bounds the pairs in flight. A pair's two arms share one slot. Use `--concurrency 1` and `--pace-ms` for a sparse pass. `--arms ministral` replays only the named arms, for a rerun that compares with earlier results for the others. The runner refuses an `--output` path that exists, so a rerun cannot overwrite earlier results. It creates the file with mode `0600` and adds one line per arm as each pair completes, so an interrupted run keeps the finished pairs. A gate refusal appears as `status_code` 403 with its `problem_code`.

Join each result's `request_id` to `parser_replay.replay_id` in the `resolve` log. `parser_replay.calls` lists the replay's extraction calls only; the tokens of every other stage are in the line's `llm_usage`. With `--stream-probe`, read `first_content_ms` from the call whose `attempt` is `first` and whose `phase` equals `parser_replay.served_phase`. The other calls are agreement samples, or parses of the whole query that the door discards once the exclusion read blanks part of it. Cost an arm from its calls' `usage`, both agreement samples and Gemini's `thought_tokens` included, and report calls with an `error` and no `usage` separately.

To remove the replay, drop the settings, then return traffic to the latest revision and drop the tag:

```bash
gcloud run services update dfo-dev-apis --region northamerica-northeast1 \
  --remove-env-vars SEARCH_PARSER_REPLAY_ENABLED,SEARCH_PARSER_REPLAY_REVISION \
  --remove-secrets MISTRAL_API_KEY,SEARCH_PARSER_REPLAY_KEY
gcloud run services update-traffic dfo-dev-apis --to-latest --remove-tags parser-replay \
  --region northamerica-northeast1
```

## Continuous Deployment (`deploy.yml`)

`.github/workflows/deploy.yml` holds the deploy steps. Three callers choose the triggers and the GitHub Environment, so dev, v2 and production run the same steps against the names their environment's variables hold:

- `deploy-dev.yml` runs in the `dev` environment, after each successful CI run on `dev` and on `workflow_dispatch`.
- `deploy-v2.yml` waits for CI on a push to `v2` and deploys in the `v2` environment.
- `deploy-prod.yml` runs in the `production` environment, on a push to `main` and on `workflow_dispatch`.

On a `workflow_run` trigger the workflow resolves the triggering branch's current tip as its deploy target rather than trusting the commit that triggered it. When that tip is the triggering run's own commit, this run's CI success already proves it green; otherwise the workflow queries the GitHub API for CI's newest run against the tip and proceeds only when it is `completed`/`success`, emitting a notice and deploying nothing otherwise. On a push or a dispatch the target is the commit the run is for. The workflow then asks whether the revision serving the apis service runs the target's code. A revision records its image by digest, so the serving commit comes from the service template, which describes the latest created revision, and it is the serving commit only in the state a finished deploy leaves: traffic follows a ready latest revision and no revision carries the `candidate` tag. In that state the commit is diffed against the target over `src/`, `packages/`, `contract/identity-v2/definition.schema.json`, `pyproject.toml`, `uv.lock`, `.python-version`, `Dockerfile`, `.dockerignore`, `log-config.json`, `scripts/warm_resolvekit_cache.py`, and the shared, dev, production and v2 deploy workflows, and a target identical to it, or one whose diff over those paths is empty, skips every later step. Any other state (a deploy that stopped part-way, a revision that never started, traffic moved by hand) is unknown, and the target deploys. A serving image tag the checkout doesn't recognise as a commit deploys, since its inputs can't be compared. On `workflow_dispatch`, the workflow still reads the service so an unreadable service fails loudly, and deploys the dispatched commit whatever the diff, so a dispatch can force a redeploy or a rollback. See `.github/scripts/deploy_decide.sh` for the exact decision.

Each caller has its own concurrency group (`deploy-dev`, `deploy-v2`, `deploy-production`) with `queue: max`, so a run queued behind one already in progress waits rather than getting cancelled, and every queued run executes in turn: a `workflow_run` queued behind another deploy resolves `dev`'s tip for itself when its turn comes, and a queued `workflow_dispatch` still deploys the commit it was dispatched from.

### Workflow Stages

1. Resolves the deploy target: the branch's current tip on a `workflow_run` trigger, confirmed
   green through the triggering run itself or a GitHub API query; the pushed or dispatched
   commit otherwise.
1. Checks that every variable in the table below is set, before any build or job runs.
1. Authenticates to Google Cloud via Workload Identity Federation (WIF) using short-lived OIDC
   tokens.
1. Reads the apis service and decides whether the target needs a deploy (`.github/scripts/deploy_decide.sh`). A service that a finished deploy left serving the target's code needs none, unless one of the scheduled `JOB_ORIGIN_CATALOGUE`, `JOB_GRAPH_RELEASE` and `JOB_SEARCH_CATALOGUE` runs another image than the serving revision's. A run that stopped or failed after the traffic move leaves a job behind, and a run whose runner was lost before the traffic move, after the graph release and search catalogue jobs moved, leaves those two ahead.
1. Points each of `JOB_ORIGIN_CATALOGUE`, `JOB_GRAPH_RELEASE` and `JOB_SEARCH_CATALOGUE` at the image of the revisions `status.traffic` gives more than 0 percent, when it runs another (`.github/scripts/deploy_reconcile.sh`), before anything else moves. A job writes only its own image's format root, so this keeps the scheduled jobs refreshing the roots the serving revision reads, even when the run stops early. Traffic split across revisions running different images has no one serving image, and the step warns and leaves every job as it is.
1. Builds the container image with BuildKit secrets and pushes it to Artifact Registry, when
   the decision is to deploy.
1. Reads the pushed image index's digest and its linux/amd64 manifest's, while the registry
   login is fresh, for the stage step's image check.
1. Points `JOB_DATASETS_MIGRATE` at the new image and executes it with `--wait`.
1. Points `JOB_PRESENTATION_MIGRATE` at the new image and executes it with `--wait`.
1. On dev and production, points `JOB_DATASETS_MAINTENANCE` at the new image. On v2 this waits for the probe. Cloud Scheduler runs its `datasets-maintenance` tasks.
1. Points `JOB_ORIGIN_CATALOGUE_CANDIDATE`, an unscheduled copy of the origin catalogue job, at the new image. The scheduled `JOB_ORIGIN_CATALOGUE` stays on the serving image until traffic moves (see [deploy/origin-catalogue.md](origin-catalogue.md)).
1. Executes `JOB_ORIGIN_CATALOGUE_CANDIDATE` with its args overridden to `-m dfo_data_tools.indexes.origin_catalogue.build.verify`, confirming a compatible catalogue is published in the new image's format root. Only when verify fails, executes the build job (`python -m dfo_data_tools.indexes.origin_catalogue.build.job`) on the candidate job and verifies again; a second failure stops the run before either service or the scheduled job moves onto the new image (see [deploy/origin-catalogue.md](origin-catalogue.md)'s "Deploy order" section).
1. Points `JOB_GRAPH_RELEASE` at the new image, by its linux/amd64 manifest's digest, so its scheduled ticks build with the new code, and executes it with its args overridden to `-m dfo_data_tools.release.jobs.verify`, confirming the new image opens the release the pointer names and builds its views. Only when verify fails, executes one build and verifies again; a second failure stops the run before either service moves onto the new image, and the last step returns the job to the serving image (see [deploy/graph-release.md](graph-release.md)).
1. Points `JOB_SEARCH_CATALOGUE` at the new image, by the same digest, and executes it with `--wait`. Its build key includes the image's commit, so the run builds the catalogue on the new image in about 90 seconds, or exits at once when the image's format root already carries its key. Then executes it with its args overridden to `-m search.catalogue.verify`, confirming a loadable build of the graph release the new image serves is published at the new image's format root, which the catalogue format and the graph release format key. A failed build or a failed verify stops the run before either service moves onto the new image, and the last step returns the job to the serving image (see [deploy/search-catalogue.md](search-catalogue.md)).
1. Stages the new apis revision (`SERVICE_APIS`) with `gcloud run services update --no-traffic`, which pins traffic to the revision serving until then, reads the revision the update created, and fails unless that revision runs the image the build pushed (the index's digest or its linux/amd64 manifest's, since a revision records its image by digest). It then tags the revision `candidate` with `gcloud run services update-traffic --update-tags` and records its name. The revision takes no traffic and has a tagged URL of its own, and the steps after it act on that name alone. Tagging through `update-traffic` leaves the template revision unnamed. `--tag` on the update would name it, and the infra repository's Terraform would clear that name, creating a revision, on every later apply.
1. Probes the named revision at the URL of its `candidate` tag (`.github/scripts/deploy_warm.sh`). It mints an ID token for the service URL as the deployer, decodes the token's `aud` claim and fails unless it is the service URL that describe returned, and calls `/api/skills`, `/api/graph/schema` and `/api/graph/schema/terms/un_system`, whose handlers wait on the skills index, the schema document and the UN terms body that the revision builds beside serving, and `POST /api/search/stated-scope`. Cloud Run throttles the CPU of an instance with no request in flight, so without these calls the builds stall until the first readers pay for them. Each call logs its HTTP status, so a 401 or 403 after a matching `aud` shows that Cloud Run refused the token on the tagged URL or the deployer lacks `roles/run.invoker`. Each route retries a 502, 503, 504 or 429, or no answer, for up to 300 seconds of its own. A route that never answers at all within its deadline is an error everywhere and ends the probe. A 404 with `cause.code` `origin_not_served` from the UN terms route (a deployment with `ORIGIN_CATALOGUE_UN_SYSTEM_ENABLED` off) skips that route with a log line. Any other status is an error, and so is a revision with no tagged URL. On `dev` a route still slow at its deadline, a 401 or 403, or an unreadable service URL or token warns. In `production` and `v2` (`REQUIRE_PROBE`) each of those is an error. Every route that runs must answer 200 before traffic moves.
1. Fails the deploy unless the probe status lets traffic move: `warm` everywhere, and on `dev` also `slow`, `forbidden` or `unavailable`. The previous revision still serves. The scheduled origin catalogue job and, on v2, maintenance still use the serving image. The last step returns the graph release and search catalogue jobs to the serving image; the migration and origin catalogue candidate jobs and, outside v2, maintenance stay on the new image while the previous apis revision serves, until the next run deploys again.
1. Updates the datasets worker service revision (`SERVICE_WORKER`, the async operations worker) using `gcloud run services update`. The probe calls no route that enqueues an operation or reaches the worker, so the worker moves only once the probe passes, and a failed probe leaves it on the serving image.
1. Moves all traffic to the probed revision by name with `gcloud run services update-traffic --to-revisions=<revision>=100`.
1. Points `JOB_ORIGIN_CATALOGUE`, `JOB_GRAPH_RELEASE` and `JOB_SEARCH_CATALOGUE` at the staged revision's image, the string the revision records, so their scheduled runs refresh the format roots the apis service reads from this point on. A job writes only its own image's format root, so the origin catalogue job moves only once traffic has moved. The graph release and search catalogue jobs already run the new image by its manifest digest, and this update leaves them on the revision's own string, so a finished deploy ends every scheduled job on the image string the decide step compares with the serving revision's. The step continues on error, so a failure lets the steps after it run and fails the run at the end.
1. Executes `JOB_DATASETS_MAINTENANCE` with `--args=settle --wait`, repeating the data statements of the migrations over rows the previous image wrote between the migration job and the service move.
1. Executes `JOB_DATASETS_MAINTENANCE` with `--args=rewrite-warnings --wait`, rewriting the stored warnings that name refs in an old shape, in the `warnings` column and in `immutable_body`, each from its own value, touching only the rows the rewrite changes. It scans `version_record` on every run, 500 rows by key to a transaction, so a failed run keeps the pages it committed, and the next run, which scans from the start, finds only the rows still in an old shape. It leaves the member sentences and any warning the rewrite cannot parse, which stays as stored, and logs the rows it rewrote. The next step's summary counts the rows still in an old shape. The step continues on error, so a failure lets the steps after it run and fails the run at the end.
1. Executes `JOB_DATASETS_MAINTENANCE` with `--args=backfill-warnings --wait`, rewriting each stored `coverage_below_scope` warning that still names members in the old member sentence, the one old shape `rewrite-warnings` leaves, since splitting its members needs graph reads. The step fails when a row failed for a cause a retry can clear, lost to a concurrent write, or was left when the task's 45-minute budget ran out; the next deploy carries on from the rows that remain. A row whose rewrite fails with a defect is logged as one ERROR line, is selected again by the next run and fails the step on every deploy until the code is fixed. A row refused for good is logged as one WARNING line on every run and sets no exit code. The summary line counts the rows still holding any old shape, `legacy_warning_refs`, which sets no exit code; a count that fails or runs past 25 s, five sixths of the store's 30-second socket bound, is logged at ERROR with a null count and sets no exit code either. The step continues on error, so a failure lets the steps after it run and fails the run at the end.
1. Executes `JOB_DATASETS_MAINTENANCE` with `--args=backfill-descriptions --wait`, writing a description record for every version row that holds none, including those the previous image wrote before the service move. A version it cannot backfill is logged as one ERROR line and tried again on the next deploy that moves the apis service to a new image or on a `workflow_dispatch` run, as is a collapse whose base holds no record; a re-run of a finished release runs no step. The step fails when the run read no version and met a failure a retry can clear (an unreachable store, a timeout or an overload), so a run in which every version failed for good exits 0 and logs each one.
1. Makes traffic follow the latest revision again and removes the `candidate` tag, in one `gcloud run services update-traffic --to-latest --remove-tags=candidate`, so a revision `infra` creates for a configuration change serves at once.
1. Fails the run unless traffic follows the latest revision at 100 percent and that revision runs the released image. An `infra` apply that updates the apis service sends the traffic and image its plan refreshed, so one that overlaps the deploy can pin traffic again or put the previous image back, and the check reports it and leaves traffic as it found it. A revision `infra` creates for a configuration change after the move runs the released image and passes.
1. Fails the run when the scheduled jobs' update or either warning step failed, naming each one that did. All three continue on error, so the description backfill, whose records read series statistics that leave the working tier, the follow step and the release check run first. Traffic then follows the latest revision without the `candidate` tag. After a failed warning step a rerun of the same commit deploys nothing, and the next deploy or a `workflow_dispatch` run runs the warning steps again from the rows that remain. After a failed scheduled jobs update a job runs another image than the serving one, so a rerun of the same commit deploys and points the job at the serving image first.
1. After a failure in settle, the description backfill or the step that makes traffic follow the latest revision again, makes traffic follow the latest revision with `gcloud run services update-traffic --to-latest`, keeping the `candidate` tag so the next run deploys. A failed scheduled jobs update or warning step fails the run only after the follow step succeeded, so it does not trigger this step. A cancelled run skips this step, since the cancellation can land before Cloud Run received the traffic move, and following the latest revision would then serve the candidate while the scheduled job writes the previous format root. Traffic stays pinned with the tag in place, and the next run deploys and points the scheduled job at whatever serves before anything else moves.
1. After a failure or a cancellation before the traffic move succeeded, points `JOB_GRAPH_RELEASE` and `JOB_SEARCH_CATALOGUE` at the image the serving revisions run, read again from `status.traffic` (`.github/scripts/deploy_reconcile.sh`). Both moved to the new image before their verify and build, and a job writes only its own image's format root, so without this step a stopped deploy would leave them refreshing roots the serving image does not read, and on a format bump the roots it reads would stop moving. A cancellation that landed after Cloud Run received the move finds the new image serving and leaves the jobs on it. A runner lost before this step leaves the jobs on the new image, and the next run's decide step finds them behind and its reconcile step moves them.

Every job the deploy executes moves to the new image before it executes, so none of them runs as the `gcr.io/cloudrun/hello` placeholder a fresh project starts with. The scheduled origin catalogue job, which Cloud Scheduler runs every 15 minutes, stays on the placeholder on a fresh project until a deploy passes the traffic move. The graph release and search catalogue jobs move to the new image before they execute, but a fresh project's first deploy that stops before the traffic move returns them to the image the apis service serves, which is the placeholder, so they too stay on it until a deploy passes the traffic move. A failed job step stops the run before the service moves to the new image.

A run that fails anywhere but a scheduled job's update or a warning step leaves one of three states, and the next run, a rerun included, deploys again from the build in each: a failure before the stage step leaves the previous commit in the template, a failure from the stage step to the release check leaves traffic pinned by name or the `candidate` tag in place, and a failed release check leaves another image serving. That costs a full deploy: about 9 minutes on `dev` and 12 in `production`, most of it the search catalogue run, the two service updates and the build. A failure in settle, the description backfill or the step that makes traffic follow the latest revision again does that before the run ends, and keeps the tag. A run that fails only in a warning step leaves the service released, with no tag, so a rerun deploys nothing. A run that fails in a scheduled job's update leaves the service released and that job on the previous image, so a rerun deploys and moves the job first. After a failed release check, traffic stays as the check found it, and the next run deploys. A failure before the move leaves traffic pinned to the previous revision, so an `infra` change to the apis service serves only after the next deploy succeeds.

On `dev` a `slow`, `forbidden` or `unavailable` probe still moves traffic, while `production` and `v2` require a `warm` result.

### Verify a database rollback

Automatic deploys and ordinary manual runs use `up`. They stop if any applied file is missing, including the newest file. Check the rollback floors below first.

Prepare the rollback through a reviewed change on the environment branch (`dev` or `main`). Keep this workflow, the `verify-rollback` command and the reviewed checksums. If the branch already checks the answer contract, retain `memo_keys.py` and bump the version for any changed contract. Keep applied migrations in the tree whenever possible. If the target image lacks a reviewed migration, the automatic run will stop at the migration check. Dispatch **Deploy dev** or **Deploy prod** from that branch with **rollback** selected and confirm the target commit.

Both migration jobs run a read-only check for that execution. Each image file must already have a matching recorded SHA-256. Each omitted migration must have run strictly after all image files and match the exact bookkeeping table, filename and raw SQL digest in `_ROLLBACK_SAFE`. Review the SQL and older application's compatibility before adding a digest. Only Datasets' additive `1000_memo.sql` currently qualifies. A pending file, missing hash, ambiguous order or unreviewed migration stops deployment. Fix forward if verification fails.

The check leaves the schema in place. It cannot infer runtime compatibility from SQL or detect unrelated manual schema edits. Other deployment steps such as maintenance still run.

### Rollback floor for the datasets v2 tables

The datasets v2 changes deploy as one train, with the merge of #830 (`088ef3576741a3dee67f9a0a72af031bc49f63e3`) first. That image is the rollback floor. It has no migration after `1001_reference_gate_registry.sql` and approves `1002` through `1017` in `_ROLLBACK_SAFE`. A rollback below it is not supported.

A rollback to the floor is possible only before the first run of `admin migrate-pins` or `admin backfill-cited-frames` without `--dry-run`. `migrate-pins` writes kept `v2_version` rows with a NULL `release`, which the floor's approval of `1007` refuses, and `datasets.pinned_version_map` rows, which `1011` refuses (`1016` shares its precondition). `backfill-cited-frames` writes `pinned_version_map` rows, and kept versions through the same planner. The map cannot be emptied without losing every kept-frame redirect, so that first run is the point of no return. After it, only a roll forward is supported. A `--dry-run` writes nothing and does not close the window.

Before that point a rollback to the floor runs in this order:

1. Turn the v2 switches off, so no route writes a version or a job. `recover` still restarts failed file jobs, inserts missing ones and writes purge rows, whatever the switches say.
1. Let every queued or running v2 job end, with the `recover` schedule still running: `recover` settles the jobs whose lease lapsed. The floor treats a v2 job as a v1 operation, so `verify-rollback` refuses `1003` while any v2 job is queued or running, and `1005`, `1008` and `1009` for the file jobs, pass jobs and deferred jobs among them.
1. Pause the Cloud Scheduler jobs for `age-operations`, `recover` and `reconcile-slot-holds`, so no scheduled task changes the rows the checks below read.
1. Give every withdrawal its `datasets.withdrawal_purge` row, which `1017` guards. A purge row comes only from `admin takedown`, once the tombstones stand, or from `recover`, for a withdrawal whose names are all tombstones; run `recover` by hand on the current image while its schedule is paused. Never write a purge row by SQL.
1. Immediately before the dispatch, count the live v2 jobs: `SELECT count(*) FROM datasets.operation WHERE kind IS NOT NULL AND state IN ('pending', 'running')` must return 0. If it does not, run `recover` by hand and check again until it does, since `recover` can add a job after the drain and after the purge step.
1. Dispatch **Deploy dev** or **Deploy prod** with **rollback** selected. `verify-rollback` accepts every crossed migration. It stops at the first refusal, so a refusal naming `1007` or `1011` means a pin command has run and the rollback is closed.

After the roll forward, resume the three schedules.

The `landing` job in `.github/workflows/migrations.yml` proves this for each pull request, against the floor and against the pull request's base. The seed writes a row in every table, so `scripts/seed_landing_rows.py release-rollback` empties the pinned map again and writes the missing purge rows, which restores the state before the point of no return; it is CI only because it writes fabricated purge rows. The seed writes no version with a NULL `release`, so `1007` has nothing to refuse. The older image's `verify-rollback` then accepts the head's schema, and its `age-operations`, `settle`, `rewrite-warnings` and `backfill-warnings` exit 0 against it under the runtime role, each without an `ERROR` line in its output. The seed holds one pin under a well-formed `user:` key, and the job fails if the floor's `settle` rewrites its principal. The leg does not run `recover`, since the floor image has no `recover` task and the task needs a Cloud Tasks queue and both buckets, which the job does not have. It does not run `backfill-descriptions`, which needs a graph release.

A migration the floor does not approve, anything after `1017`, fails the floor leg by design. Such a migration needs a new floor: an image that has been deployed and approves it, named here and in the `landing` job's matrix.

These operator commands run on the current image only, and never during the migrate step: `admin migrate-pins`, `admin takedown`, `admin load-id-map` and `admin prove-ops`. The floor image does not contain them. `reconcile-slot-holds` is a scheduled task, paused with the others above.

Before the image that registers write grants (migration `1017`) takes traffic, let every queued or running v2 job end. A writer older than the grants registers no object names, so a takedown finds its objects only by listing, and `recover` reports them on a `datasets_withdrawn_objects_found` line.

A charged `hold` row (migration `1013`) that the floor ends leaves its units spent. The account's allowance for that UTC day is lost, and nothing refunds it after the roll forward.

### Keeping a manual rollback

Every push deploys its commit while the environment's caller workflow is enabled, whatever traffic someone set by hand. The caller is `deploy-prod.yml` for `production` and `deploy-dev.yml` for `dev`. Disabling a workflow stops new runs from being triggered, but it does not cancel a run that has not completed (`pending` in the concurrency queue, `waiting` for approval, `queued` or `in_progress`), and such a run replaces the rollback when it moves traffic. To keep a rollback in `production`, disable the caller, then cancel or wait for every run the listing below prints, then roll back:

```sh
gh workflow disable deploy-prod.yml -R DevelopmentFinanceObservatory/apis
gh run list -R DevelopmentFinanceObservatory/apis --workflow deploy-prod.yml --json databaseId,status -q '.[] | select(.status != "completed")'
gh run cancel <databaseId> -R DevelopmentFinanceObservatory/apis
gcloud run services update-traffic <service> --to-revisions=<revision>=100 --region=<region> --project=<project>
```

A merge while the caller is disabled starts no run, and enabling the caller starts none either. When a fix is merged, enable the caller and dispatch it, which deploys whatever traffic serves:

```sh
gh workflow enable deploy-prod.yml -R DevelopmentFinanceObservatory/apis
gh workflow run deploy-prod.yml -R DevelopmentFinanceObservatory/apis --ref main
```

For `dev`, use `deploy-dev.yml` in the same commands, and `--ref dev` in the dispatch.

### Recipe migration to schema version 2

A stored recipe states its form in `schema_version`. Version 2 is the canonical form the analysis route writes: anchor roots on the top node and roots numbered by the route's walk, root options as the route writes them, no legacy `kind` column, every root in a rendering the analysis runner reads and none stating a scope, every root copied from a data-mcp mint record judged `rendering_shared`, every constant-price unit pin naming its deflation basis, and no owner's `frozen` mark. Version 1 is the form its writer sent. From the release of step 1 the recipe store keeps every recipe it is sent at version 2 that the sweep's rewrite can bring there. `datasets-maintenance normalise-recipes` brings every version 1 row to version 2 in one Datasets transaction and writes nothing in the Presentation database: the recipe row holds a derived frame's identity, card revisions record no derived frame's hash, and a cached analysis answer naming a row's old hashes misses and is computed again. The hashes leave `schema_version` out, so the mark moves neither. A root whose options the sweep rewrites keeps the options it found in `read_options`, which no hash reads, so `datasets-maintenance diff-recipes` still replays the row on the files its stored frame was computed from.

The cutover runs as one short window per environment, dev before prod. dfo-infra's infra#262, which adds the reference gate job and its read-only identity, and infra#266, which gives the datasets worker and the maintenance job 6 GiB, apply in the environment first. The apis services then move onto the newest release with strict reads and the write fence off. The sweep, the backfill and the reference gate settle the table, and dfo-ai's release that replays version 2 alone deploys straight after: its deploy workflow executes the reference gate job and moves the service only when the job exits 0. A second sweep and gate confirm the table, and strict reads turn on last, once that dfo-ai release serves. Strict reads are the analysis route's refusal of a derived root whose recipe is not at version 2, and one setting turns them on: `DATASETS_ANALYSIS_REFUSE_UNMIGRATED_RECIPES` (`config.DatasetsBuildSettings.analysis_refuse_unmigrated_recipes`), off when unset.

The gap runs from the apis traffic move of step 1 until the dfo-ai release of step 3 serves all traffic. The dfo-ai release serving before step 3 reads recipe version 1 alone and refuses any recipe stating another version as `recipe_invalid`. While the gap lasts, its card refreshes and replays of every recipe a route stores at version 2 or the sweep migrates refuse, and each card keeps the last chart it drew. A dfo-ai rollback below the release of step 3 after the sweep brings the same refusals back, and cards stay on their last chart until dfo-ai rolls forward. A dev rehearsal of the steps measures the gap: time it from the apis traffic move to the dfo-ai release serving all traffic before running the steps in prod.

After step 1 a version 1 row appears only where the rewrite cannot settle a body. Every route that stores a recipe writes through `recipe_store.LiveRecipeStore.write_recipe`: the analysis route, the publish door (`POST /api/datasets/frames/publish`) and the recipe route (`PUT /api/datasets/frames/{spec_id}/{content_version}/recipe`). That write brings a version 1 body to version 2 by the sweep's own rewrite (`maintenance.normalised_record`), with its hashes recomputed and each rewritten root's former options in `read_options`, and refuses with `request_invalid` (400) a version 2 body outside the canonical form, naming its faults; the publish door asks before it stores the frame, so a refused publish leaves no version behind. A version 1 body the rewrite cannot bring to version 2, such as one holding a root that states a scope the sweep cannot prove, is stored as sent at version 1 and logs one `datasets_recipe_stored_unnormalised` warning with its `reasons`, `spec_id` and `route`; the reference gate fails on each such row the sweep can settle, and a later sweep settles it. A version 1 body whose anchor hoist changes the roots its latest period is taken over, which the sweep writes only under `--allow-moved-periods`, is stored as sent too, logged with the reason `periods_moved`. A version 1 body whose canonical replay key a version 2 row of the same recipe holds is stored retired beside it, as the sweep retires such a row. The sweep writes version 2 alone. Besides those stored rows, a version 1 row comes back from `restore-recipes`, which puts back the rows a sweep run rewrote, or from a rollback of the apis services below the release of step 1.

dfo-ai sends version 1 recipes until its release of step 3, each brought to version 2, stored as sent or refused as above:

- its in-process recipe build and frame publish: `common.recipe.build_recipe`, sent through `presentation_mcp.frame_publish` by `PlatformAssembler.publish_frame` when a card saves a frame apis does not serve (`PlatformAssembler._ensure_published_pair`) and when a live refresh publishes its replay (the publish stage of `harness.recipe_replay`), and through `common.live_apis.LiveApisClient.put_recipe`. Every dfo-ai release before the one that replays version 2 alone carries it, and that release, whose `deploy/recipe-reader-version` holds 2, removes it;
- `harness.recipe_backfill`, with `--write` or `--publish-unserved`, run by hand. Its `--publish-unserved --references` reads every disposition of the list, `artifact_expired` included, and publishes a recipe for each `recipe_missing` line. No dfo-ai release carries these options after the one of step 3 removes them. Run it from a detached dfo-ai checkout at commit `64c1eef0`, the last commit that has them, after `uv sync --frozen --all-packages`. It reads each recipe from dfo-ai's frame bucket (`FRAME_STORE_BUCKET`, `dev-fin-observatory-ai-materialisation-store` in dev), so it needs credentials that can read that bucket: the ai runtime service account, or a user with object read on it. The apis service account cannot read it. It also needs `DFO_APIS_URL` set to the environment's apis, through `gcloud run services proxy` for one, and `PRESENTATION_PUBLIC_URL` and the publish principal that the dfo-ai `.env` provides.

The two dfo-ai writers are the only callers that send a recipe; dfo-website and dfo-pipelines send none. dfo-ai's release that removes its writer holds no replay of a version 1 recipe, so it also turns on dfo-ai's strict reads (`recipe_replay._parsed` and `live_refresh._normal_form_and_roots` refuse one as `recipe_not_migrated`). On the dfo-ai side the two come in one image.

`datasets-maintenance list-frame-references` lists every card's latest revision and every slot of a live share's latest revision that draws a frame, and gives each the first disposition that applies, in the order of this table. A live slot is listed with the frame its newest-data check serves now (`presentation.share_slot_check`), which live refresh moves to newer pairs, and again with the frame its revision records when the two differ, since the slot falls back to that frame when a check fails. It reads every card and share slot from one snapshot of the Presentation database, so the list is one instant's and a write landing during the run changes none of it. A snapshot covers the instant it is taken and no write after it, so a run passes for the cutover only once no writer of an unsafe reference still serves, which is the gate run of step 4. It exits 0 when every reference is `served` or its pair is accepted in the disposition it takes now, 1 otherwise, and 2 when it cannot finish.

| Disposition         | The reference's pair                                                                                                                                                                                                                                                                                                           | Settled by                                                                                             |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------ |
| `artifact_missing`  | is a dataset pair with no version row; is revoked, or its base version is, under its id or a served id bound to it; has a quarantined id; has a stored frame past the card load's admission bounds, which a refresh of the same rows meets again; or is derived, with a stored frame the card load refuses and a frozen recipe | nothing the sweep does: the card cannot be drawn; settle it with its owner or accept it                |
| `recipe_missing`    | is derived (`ops_`), and apis holds no recipe for it and may hold no version of it                                                                                                                                                                                                                                             | a publish from the bucket, which restores both (step 2)                                                |
| `recipe_frozen`     | is derived, its stored frame loads, and its recipe is one the runner never computes again: a root in a rendering it does not read, such as a pivot, a root marked `rendering_shared` true, a body it cannot walk, or the owner's `frozen` mark (`--accept` in step 2)                                                          | nothing: the card keeps the frame it loads; the owner accepts it                                       |
| `recipe_unmigrated` | is derived and its recipe does not state version 2, with nothing frozen in it                                                                                                                                                                                                                                                  | the sweep (step 2)                                                                                     |
| `artifact_expired`  | has a stored frame the card load refuses now, such as one past working retention                                                                                                                                                                                                                                               | a refresh: a dataset refresh renders the frame again and a derived replay computes it again; accept it |
| `served`            | is a dataset pair whose stored frame loads, or a derived pair whose stored frame loads and whose recipe the runner replays                                                                                                                                                                                                     |                                                                                                        |

A pair's stored frame is judged by the card load's own rule (`dfo_apis.presentation.frames.locate.drawable_frame`), for a dataset and a derived pair alike, and by the load's admission check (`dfo_apis.presentation.frames.admission.frame_refusal`): a frame1 document recorded past `DATASETS_FRAME1_DECODE_MAX_BYTES`, or a canonical frame of a version recording more than 250,000 rows, reads `artifact_missing`. A published frame records no rows, and the publish door bounds its rows as the load does. and a derived pair's recipe by the analysis runner's own verdict (`dfo_apis.datasets.analysis.recipes.replay_verdict`), so a recipe body the runner cannot read is listed as frozen and the run goes on. A row the sweep can settle reads `recipe_unmigrated` whatever its frame's age, and after the sweep it reads `artifact_expired` if its frame aged out. A derived pair apis holds a recipe but no version of is judged as a pair whose frame the load refuses, so it reads `recipe_unmigrated`, `artifact_missing` or `artifact_expired` by its recipe's verdict, and `recipe_missing` only with no recipe row. A frame the load's rule finds counts as loading only once a metadata read, with the Job's runtime identity, finds its object in its bucket, so a link whose object the bucket deleted reads as a frame the load refuses: `artifact_missing` for a frozen recipe and `artifact_expired` for any other pair.
The reference gate is `datasets-maintenance reference-gate`, the one command of its own job, `$JOB_DATASETS_REFERENCE_GATE` below (`<namespace>-datasets-reference-gate`, dfo-infra's apis output `datasets_reference_gate_job_name`). The apis deploy workflow leaves the job's image alone, so step 1 points it at the new image. It runs the listing to the execution's logs with the exceptions the job's definition names: `SPEC_ID@CONTENT_VERSION=DISPOSITION` entries, the `--accept` form of the listing. The list goes in an object in the pinned bucket, such as `gs://$PINNED_BUCKET/reference-gate/accepts-<stamp>.txt`, in UTF-8, one entry or more per line separated by U+0020 spaces or tabs, lines ending in `\n` or `\r\n`, with a line starting `#` read as a comment. Anywhere in the text, comment lines included, the gate refuses a `\r` outside `\r\n`, a control character other than tab and newline, a format character such as the byte order mark or U+202E, a line or paragraph separator, and a space other than U+0020, such as U+00A0. `REFERENCE_GATE_ACCEPTS_URI` on the job names that object with its generation, `gs://$PINNED_BUCKET/reference-gate/accepts-<stamp>.txt#<generation>`, so the gate reads those bytes alone and a rewritten object fails it until dfo-infra names the new generation. The pinned bucket has no lifecycle rule, and the job's identity reads it. A short list may instead go in `REFERENCE_GATE_ACCEPTS`, in the same form, since Cloud Run caps one variable's value at 32 KiB, and dev's 975 entries take 86 KB. The gate accepts what either names, and its `datasets_reference_gate_accepts` line counts the entries each source holds and names the object's `generation` and `sha256`. It then judges every recipe row not at version 2 and fails on each `settleable` one the exceptions do not name as `recipe_unmigrated`, one `datasets_reference_gate_unswept` line per row, whether or not a card draws it, since a derived root nested in another recipe is read through that recipe alone. It exits 0 when both pass, 1 otherwise, and 2 when it cannot finish: a malformed exception, an entry whose spec id or content version is no stored id (a flag form, an inline comment or entries joined by a comma) or whose ids are of two families (`spec_` with `ocv_`, or `ops_` with `cv_`), a character the text may not hold, named with its line and column, a pair the two sources name in different dispositions, a URI that pins no generation, or an object it cannot read exits 2 with one `datasets_maintenance_failed` line naming the object and the cause, before it judges anything. A pass means no writer stored a version 1 row after the last sweep it saw. The job takes no arguments, and its identity reads both databases and both artifact buckets and writes none of them, so executing it needs `run.jobs.run` alone. dfo-ai's deploy workflow executes it before an image that replays version 2 alone takes traffic. The job's environment, `REFERENCE_GATE_ACCEPTS_URI` and `REFERENCE_GATE_ACCEPTS`, is set in dfo-infra's apis stack, per environment, and changes only by an apply there.

1. Once infra#262 and infra#266 have applied in the environment, move the apis services onto the newest release, `$RELEASE_SHA`, with `DATASETS_ANALYSIS_REFUSE_UNMIGRATED_RECIPES` and `DATASETS_RECIPE_WRITE_FENCE` unset. Before the services move, the apis deploy applies the eight datasets migrations this release adds, in order: `0053_frame_recipe_preimage.sql`, which creates `datasets.frame_recipe_preimage`, where the sweep writes each row's pre-image; `0054_reference_gate_reader.sql`; `0055_version_artifact_move_facts.sql`; `0056_analysis_answer_facts_basis.sql`; `0057_version_root_reads.sql`; `0058_version_record_labels_incomplete.sql`; `0059_move_facts.sql`; and `0060_frame_run_warning_reporter_count.sql`. They only add. `0054_reference_gate_reader.sql` grants the role `reference_gate_reader` its reads, and `0059_move_facts.sql` grants it `datasets.move_facts`, so both need infra#262, which creates that role: without it 0054 fails, and 0055 to 0060 do not apply. It also points the maintenance job at the new image. It leaves the reference gate job's image alone, so point that job at the same image:

   ```sh
   IMAGE="$REGION-docker.pkg.dev/$PROJECT_ID/$AR_REPO/dfo-apis:$RELEASE_SHA"
   gcloud run jobs update "$JOB_DATASETS_REFERENCE_GATE" --image="$IMAGE" --region="$REGION" --project="$PROJECT_ID" --quiet
   ```

   From the traffic move every route stores each new recipe at version 2 where the rewrite can bring it there, so dfo-ai's frame publishes and recipe writes are stored at version 2 too, and the gap opens. A dfo-ai recipe the rewrite cannot bring there is stored as sent at version 1 and logged as `datasets_recipe_stored_unnormalised` with its skip reasons, as an earlier release stored it, and the reference gate fails on it where the sweep can settle it: a body whose hashes do not reproduce, a tree holding an op-spec the engine does not parse or anchors it cannot place, a root stating a scope that is no fixed point of its spec, a root in a rendering the runner does not read, a root whose rewrite needs roles its version cannot say, or a pin with no single deflation basis. With the setting off, a run that stores its answer reads a derived root on a version 1 recipe over its recorded roots, as a computation storing nothing does, and refuses a frozen recipe as with it on: `recipe_frozen` (422, `do_not_retry`) for a body it cannot walk or the owner's acceptance, and `rendering_not_recorded` for a root it does not read or one marked `rendering_shared`. A version 1 recipe whose own hashes are not those of the recipe a run computes from it answers a bare replay with `internal_error`, since the store keeps the row's recipe; the sweep of step 2 brings such a row to version 2.

1. Survey, dry run and settle, then run the sweep, list the references, backfill and pass the gate. The survey and the dry run write nothing, the dry run being the sweep's own statements run over a temporary copy of the rows it reads and rolled back. `--runner-since` is when the analysis route first wrote a recipe in the environment, the creation time of the first revision of the apis service that served `POST /api/datasets/analysis`, with its UTC offset:

   ```sh
   gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
     --wait --args=normalise-recipes,--survey,--runner-since=$RUNNER_SINCE
   gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
     --wait --args=normalise-recipes,--dry-run,--runner-since=$RUNNER_SINCE
   ```

   The `datasets_recipes_surveyed` line gives `newest_copied_recorded_at`, the newest row holding a root copied from a data-mcp mint record, which says whether a writer of copied records still writes, and `uncounted_before_runner`, the rows not at version 2 recorded before `--runner-since` whose roots carry no `stat_var_count`: data-mcp rows from before the count, which the sweep leaves at version 1 as `count_unrecorded`. The dry run's `datasets_recipe_normalise_skipped` lines list each row the sweep would leave at version 1, with its `spec_id` and `content_version`, `reason`, every reason in `reasons`, what settles it in `settle`, its `verdict`, and the detail of its reasons. A `settleable` row is one an operator may still settle; a `frozen` row, named with its reason in `frozen`, is one the runner never computes again: a root in a rendering it does not read (`root_not_read`), a root marked `rendering_shared`, a body it cannot walk (`body_unreadable`), or the owner's acceptance (`accepted`). Settle each `settleable` row before the sweep. A pin the sweep cannot give a deflation basis is listed under the line's `pins` with its name, the roots feeding it, those whose version cannot tell, and its `candidate_bases`, the bases its readable roots deflated on. Settle each with `--basis SPEC_ID@CONTENT_VERSION:PIN=BASIS`, one of that pin's candidates, or every pin of the row with `--basis SPEC_ID@CONTENT_VERSION=BASIS` when one basis is a candidate of each. A `count_unrecorded` row is settled with `--shared SPEC_ID@CONTENT_VERSION=true|false` once its roots have been checked by hand: `true` when a root's recorded options may be another request's, which freezes the row's cards, and `false` when each root states its own rendering. The sweep writes the mark on every root of the row and treats them as data-mcp copies. Each flag is repeated per row and names a row once; a flag the sweep cannot apply, or a row named twice, stops the run before it writes with a `datasets_recipes_normalise_refused` line naming it. A row the sweep cannot read at all skips as `form_unreached` with the exception class in `error`, and is fixed in the table by hand. A row whose rewritten body would pass `publish_models.MAX_RECIPE_BYTES` skips as `over_size` and is shortened by hand. A root stating a scope is cleared only where the registered definition of its `dataset.spec_id`, with the scope applied, hashes to that `spec_id` again, the identity data-mcp served; any other skips as `scope_unverified`, naming the root in `unverified_scopes`. Pass the same flags to the dry run again until every row left is frozen or one the owner accepts as frozen. The `datasets_recipes_normalised` line also counts `periods_moved`, the rows whose anchor hoist changes the roots their latest period is taken over, and `frozen_recipes`, `frozen_cards` and `frozen_revisions`, the rows the sweep writes holding a root marked `rendering_shared` true, which data-mcp refuses to replay, and the cards drawing them. Rows whose period moves stop the dry run and the real run alike with a `datasets_recipes_normalise_refused` line counting `periods_moved` until `--allow-moved-periods` is given, so a dry run shows the summary only once it takes that flag too. The sweep reads the cards from the Presentation database before its transaction opens; when that database cannot answer, `frozen_cards` and `frozen_revisions` are null, `presentation_error` names the failure, and the run goes on.

   Add `--accept SPEC_ID@CONTENT_VERSION` to the dry run for each row the owner may accept. Each acceptance ends every further analysis on the cards that draw the row's frame, such as narrowing a chart or a stored analysis built on it, so decide each one with the owner card by card: a dry run with the `--accept` flags names, on each accepted row's skip line, `card_heads` and `share_slots`, the card heads and live share slots drawing it, and the summary totals them as `accepted_card_heads` and `accepted_share_slots`, null when the Presentation database cannot answer. The services of step 1 read a recipe body holding the mark, so the sweep writes it in this step. The run writes the owner's mark, the row's first skip reason, as the body's `frozen` member, moving neither hash nor `schema_version`, and a later run that brings the row to version 2 drops it. Each skip line names the mark a row holds in `accepted`, and the summary's `accepted` counts those rows. An `--accept` naming a version 2 row or a row twice stops the run before it writes with a `datasets_recipes_normalise_refused` line listing it in `accepts_refused`, and the task exits 2. The sweep judges the other accepts once it knows which rows it writes, so a row it leaves as `replay_key_held` takes its mark, and an `--accept` naming a row it writes (`row_normalised`) rolls the whole transaction back with the same line and exit status. `--survey` beside an `--accept` refuses it as `survey_reads` and exits 2.

   Before that sweep, turn on the write fence: set `DATASETS_RECIPE_WRITE_FENCE` to `true` in the apis service's environment (`env_vars` in dfo-infra's `infra/stacks/apis/main.tf`) and apply. With the fence on, the publish and recipe routes refuse a recipe stating version 1 that the rewrite cannot bring to version 2 with `request_invalid` (400), naming its skip reasons, and store nothing. dfo-ai's release that sends version 1 recipes serves until the traffic move of step 3, so without the fence it can store such a row after the gate passes and before that move; no sweep rewrites the row, and the release of step 3 refuses it as `recipe_not_migrated`. Keep the fence on through the traffic move of step 3. While it is on, the backfill below gets the same refusal for such a recipe, so its pair stays `recipe_missing`: settle it with its owner or accept it.

   Run the sweep with the flags the last dry run took, its `--accept` flags included, at a time of low traffic. The sweep writes every row in one transaction and locks each row it plans as it reaches it, holding every lock until it commits, so an analysis request writing a locked row waits for the rest of the run. The dry run locks no stored row, since it runs the same statements over a temporary copy of the rows the sweep reads:

   ```sh
   gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
     --wait --args=normalise-recipes,--runner-since=$RUNNER_SINCE,--basis=$PAIR:$PIN=$BASIS,--shared=$PAIR=$MARK,--accept=$PAIR
   ```

   The `datasets_recipes_normalised` line names the run's `run_id`; keep it, since it is what `restore-recipes` takes. The run exits 1 while it leaves any `settleable` row, and 0 once every row it leaves is frozen, the owner's accepted rows included. `SELECT count(*) FROM datasets.frame_recipe WHERE recipe ->> 'schema_version' IS DISTINCT FROM '2'` must then equal the rows its skip lines name. A count above it means a restore, an apis release older than step 1, or a write since the run that the rewrite could not bring to version 2 (logged as `datasets_recipe_stored_unnormalised`) stored version 1 rows after the run, and a second run picks them up. A row a route stored with the same replay key while the sweep ran is listed as `replay_key_held` naming that row, and a second run retires it beside that row. A request whose recipe write finds its replay key taken by a row the sweep moved looks for the replay once more and answers that row.

   Then list every card and live share slot drawing a frame and hand the list to the backfill. The maintenance job writes the list to a new object in the working bucket, which its runtime identity may create objects in and whose 30-day age rule removes the list; `$WORKING_BUCKET` is `dev-fin-observatory-datasets-working` in dev and `prod-fin-observatory-datasets-working` in prod. `$PINNED_BUCKET`, which holds the gate's exceptions, is dfo-infra's `datasets_pinned_bucket_name`: `dev-fin-observatory-datasets-pinned` in dev and `prod-fin-observatory-datasets-pinned` in prod. Copy the list down and hand it to the backfill, run from the detached dfo-ai checkout at `64c1eef0` described above, with its environment set:

   ```sh
   REFERENCES="gs://$WORKING_BUCKET/maintenance/frame-references-$(date -u +%Y%m%dT%H%M%SZ).jsonl"
   ACCEPTS=""  # ",--accept=SPEC_ID@CONTENT_VERSION=DISPOSITION" once per accepted pair
   if gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
     --wait --args=list-frame-references,--out=$REFERENCES$ACCEPTS; then
     GATE=0
   elif gcloud storage ls "$REFERENCES" >/dev/null 2>&1; then
     GATE=1
   else
     GATE=2
   fi
   echo "list-frame-references exit $GATE"
   if [ "$GATE" -ne 2 ]; then
     gcloud storage cp "$REFERENCES" references.jsonl &&
       python -m harness.recipe_backfill --publish-unserved --references references.jsonl  # in the dfo-ai checkout at 64c1eef0
   fi
   ```

   Each line names a reference and its `disposition`; the last line holds the `totals`. The execution's logs carry one `datasets_frame_references_listed` summary line. `gcloud run jobs execute` fails alike when the listing exits 1 or 2, so the block reads the listing's exit from the object: the listing writes the list on exit 0 and 1 and none on exit 2, when the run or its write fails. The block prints that exit, copies the list down and runs the backfill on 0 and 1, and stops on 2, whose cause the execution's logs give. The run refuses to overwrite an object, so each run takes a new timestamp. dfo-ai's backfill counts every line other than `recipe_missing` and leaves it alone.

   Run the listing again, with the backfill after each listing, until it exits 0. A `recipe_missing` line names a recipe the backfill has not published yet. The publish door stores the backfill's recipe at version 2, or stores one it cannot bring there as sent at version 1, so the pair reads `recipe_unmigrated` or `recipe_frozen` on the next listing, as those lines say. A version 2 body outside the canonical form is refused with `request_invalid` naming its faults and stores nothing, so the pair stays `recipe_missing`: settle it with its owner or accept it. A `recipe_unmigrated` line names a row the sweep left at version 1, which fails the gate until it is settled or the owner accepts it. A `recipe_frozen` line names a card or share slot on a recipe the runner never computes again, which keeps the frame it loads. An `artifact_missing` line names a pair no read can draw, for a reason the table gives; settle it with its owner. An `artifact_expired` line names a frame the card load refuses until a refresh restores it. Pass each pair the owner has accepted as `--accept=SPEC_ID@CONTENT_VERSION=DISPOSITION`, the disposition its lines show, one flag per pair, each appended to `ACCEPTS` after a comma. An acceptance covers every card and share slot drawing that pair while the pair takes that disposition, so a pair the owner has not accepted fails the gate, and so does an accepted pair that takes another disposition, as a `recipe_frozen` pair whose frame ages out and turns `artifact_missing`. The summary line lists the accepts that matched a reference in `accepted` and those that matched none in `accepts_unmatched`. An `--accept` naming a disposition alone exits 2. Acceptance is keyed on the pair, not the card, because an owner's edit gives a card a new revision, and a pair in the same state is the same frame whatever card draws it.

   Once the listing exits 0, write the entries the last listing took to a new object in the pinned bucket and read its generation:

   ```sh
   ACCEPTS_OBJECT="gs://$PINNED_BUCKET/reference-gate/accepts-$(date -u +%Y%m%dT%H%M%SZ).txt"
   # One SPEC_ID@CONTENT_VERSION=DISPOSITION per line. The upload creates the object or fails,
   # so the generation described next is the one this upload wrote.
   gcloud storage cp --if-generation-match=0 accepts.txt "$ACCEPTS_OBJECT" &&
     GENERATION=$(gcloud storage objects describe "$ACCEPTS_OBJECT" --format='value(generation)') &&
     echo "REFERENCE_GATE_ACCEPTS_URI=$ACCEPTS_OBJECT#$GENERATION"
   ```

   Set `REFERENCE_GATE_ACCEPTS_URI` on the gate job in dfo-infra to the printed `#<generation>` URI, apply, and execute the reference gate job until it exits 0:

   ```sh
   gcloud run jobs execute "$JOB_DATASETS_REFERENCE_GATE" --region="$REGION" --project="$PROJECT_ID" --wait
   ```

1. Retire dfo-ai's version 1 writer as soon as the gate of step 2 exits 0: deploy dfo-ai's release that replays recipe version 2 alone, which closes the gap once it serves all traffic. Its deploy workflow executes the reference gate job just before the service moves and refuses the deploy unless the job exits 0. Since step 1 a route stores a version 1 row only for a body the rewrite cannot settle, so the pass of step 2 still holds unless such a write, a restore or a reference's change of disposition added a row since; a run that exits 1 names what to settle, as step 4 reads it, before the deploy is dispatched again. That release also turns on dfo-ai's strict reads.

   Keep the write fence of step 2 on until this release serves all traffic and no earlier dfo-ai revision runs an instance. dfo-infra sets session affinity on the dfo-ai service (`session_affinity` in `infra/stacks/ai/main.tf`), and affinity takes precedence over the traffic split, so a client holding its cookie can still reach a revision at 0% while that revision has an instance. That revision refuses each migrated recipe as `recipe_invalid` and sends version 1 recipes, which the fence refuses. A revision outside the traffic split and without a tag keeps no minimum instance and stops once idle; a tagged one stays started, so remove its tag. Read each earlier revision's instances in Cloud Monitoring (`run.googleapis.com/container/instance_count`, filtered on `revision_name`) before lifting the fence. The fence covers recipe writes alone. A reference that starts failing after the gate passes, such as a card whose frame ages out and turns `artifact_expired`, is not fenced, and the gate run of step 4, after the traffic move, catches it.

1. Run the sweep again, dry run first, then execute the reference gate job until it exits 0. This sweep finds a version 1 row only where a restore, an apis rollback below step 1 or a write the rewrite could not bring to version 2 left one, and the gate confirms no writer stored a settleable one after it. This pass is the cutover's gate, and it holds until a restore or a rollback of either side below those releases brings a version 1 row back. If it exits 1, read its lines: a `datasets_reference_gate_unswept` line or a `recipe_unmigrated` reference names such a row, which another sweep settles; a `recipe_missing` reference names a recipe no serving release publishes, which the backfill publishes from the dfo-ai checkout at `64c1eef0`; an `artifact_missing`, `artifact_expired` or `recipe_frozen` reference is settled with its owner or added to the exceptions by pair. If it exits 2, the execution's logs give the cause. Until a run exits 0 the cutover is not done.

1. Turn on strict reads, only after the dfo-ai release of step 3 serves and a run of step 4 exited 0 in that environment: set `DATASETS_ANALYSIS_REFUSE_UNMIGRATED_RECIPES` to `true` in the apis service's environment and apply. dfo-infra's apis stack sets the service's environment (`env_vars` in `infra/stacks/apis/main.tf`), which holds no entry for it yet. From the revision that reads it, the analysis route refuses a derived root, bare or nested, whose recipe does not state version 2, holds no root stating a scope, and that nothing freezes with retryable `recipe_not_migrated` (503, `retry_mode` `retry_after_delay`, `Retry-After` 3600). A computation that stores nothing, as `verify` and `diff-recipes` run, still reads a version 1 row. A version 1 row holding a root that states a scope refuses `rendering_not_recorded` (`do_not_retry`), naming that root, in every run and with the setting on or off, since only a sweep clears a scope and a row it left `scope_unverified` stays so until an `--accept`. Turning the setting off again restores the reads of step 1 without moving the image.

From step 1 every route stores each new recipe at version 2 where the rewrite can bring it there, and from step 2 the sweep brings the rest there, its pins carrying `deflation_basis`. From step 1, roll the services back only to an image that reads schema version 2 recipes and whose frame grammar is 1.2.0 or later; a rollback below the release of step 1 also brings back a store that keeps a version 1 body as sent, so sweep again once the services move forward. Once a route has written a version 2 row, a dfo-ai release below that of step 3 refuses those rows as `recipe_invalid`, so a dfo-ai rollback leaves cards on their last chart until dfo-ai rolls forward. A dfo-ai rollback below the release of step 3 brings back its version 1 sends, which the store still brings to version 2, and dfo-ai's deploy workflow runs the gate again when it moves forward. Once the sweep of step 2 has written an owner's mark, roll the services back no further than the release of step 1, which reads a recipe body holding it; a restore of that run takes the marks off. `restore-recipes` undoes the sweep's rewrites and accept marks only: it puts back the rows a sweep run wrote or marked and leaves every row a route stored at version 2, so it lowers neither floor once a route has written.

In the savepoint of each rewrite, and of each `--accept` mark, the sweep writes one row to `datasets.frame_recipe_preimage`: the run's `run_id` and `run_at`, the pair, the `schema_version` the old body states, the old `recipe`, `normal_form_hash`, `replay_key` and `superseded_at` copied from the row, and the columns the sweep wrote, under `swept_`. A rewrite the route's key race rolls back leaves none, and a dry run or a failed run leaves none. `datasets-maintenance restore-recipes` puts back, in one transaction, every row a run rewrote or marked, or one row with `--pair`, so a restore undoes the sweep's rewrites and its accept marks:

```sh
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=restore-recipes,--run=$RUN_ID
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=restore-recipes,--run=$RUN_ID,--pair=$PAIR
```

A restored row holds the body, hashes and `superseded_at` the run read, copied from the pre-image in the database. A row whose live columns are no longer the ones the run wrote, as after a later supersede, is refused with a `datasets_recipe_restore_row_refused` line (`changed_since_run`) and left as it is; add `--force` to restore it anyway. A row whose old replay key another row of the run holds waits until that row is put back: the restore retries such rows pass after pass while a pass restores one, so a key the sweep moved from one row to another goes back in one run. A row still blocked when a pass restores none is refused as `replay_key_held`, naming the holder: a live row outside the run, or a row of a cycle in which each row waits on the next, which no restore resolves. The `datasets_recipes_restored` line counts `preimages`, `restored`, `forced`, `already_restored` and `refused`, and the task exits 1 when it refuses any row. A second restore finds each row already restored and changes nothing, so a restore that refused a row on a key a row outside the run holds is run again once that holder has moved off it. With no pre-image for the run and pair it writes one `datasets_recipes_restore_no_preimage` line (`preimage_not_held`) and exits 1. A restore leaves the floor above where it is, since the rows the routes stored keep version 2. Rows the restore puts back state version 1 again. The dfo-ai release of step 3 refuses their card replays as `recipe_not_migrated`, and from step 5 the analysis route refuses a derived root on them the same way, until the next sweep.

### Party-kind coverage after the services move

`datasets-maintenance backfill-party-kind-coverage` runs by hand, once per environment, after the first deploy whose image counts a party in an output profile's `party_kind` coverage where every layout fills its cells on the role column's axis: a long download, which reads each row for its own dataset, and a pivot, which reads the party once over the datasets the frame serves it from. A profile minted by an earlier image counted a party for no dataset and on any axis, so the options document can misstate a party column's kind coverage for a party that is a total in one dataset and a party in another. The task reads each version's stored frame, counts its `party_kind` coverage again under the served graph release's code index, and rewrites the profile's `party_kind` entries in the version row's `output_profile` column and in its stored body where the count differs, each entry in its place. The write takes the version's link lock, writes only over the profile it counted from, and sets the body's `output_profile` alone, so it keeps any other writer's change to the profile or the body. A new entry takes its place by the profile's own role columns, the order a mint writes them in. It reads no graph, so a party it names as missing carries the label the profile already holds for it, or none.

Run it as an execution of the maintenance job, dry run first, with the environment's values for the three variables:

```sh
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=backfill-party-kind-coverage,--dry-run
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=backfill-party-kind-coverage
```

Each run writes one `datasets_party_kind_backfilled` line counting the versions `refreshed` (on a dry run, those it would rewrite), `unchanged`, `frame_gone` (no tier holds the frame, so the row is left as it is), `changed_under_run` (the profile changed while it counted) and `copies_differ` (the row's `output_profile` column and its body's copy differ, which needs a hand repair), with `failed` and `dry_run`. Each row whose copies differ gets one `datasets_party_kind_backfill_copies_differ` `ERROR` line, and the run exits 1. Each version that fails gets one `datasets_party_kind_backfill_failed` line with its `subject_id`, `content_version` and traceback, and the run exits 1. A second run changes nothing. Rolling back after the run is safe: an older image reads the rewritten profile as it reads any other.

Manual deployments trigger via `workflow_dispatch` in GitHub Actions and always deploy the
dispatched commit, whether or not it's already live, since dispatch exists to force a redeploy
(to re-run the migration jobs, for instance, or to roll back). Roll back by dispatching the older
commit rather than by moving traffic in the Cloud Run console: dispatch also points the
scheduled origin catalogue, graph release and search catalogue jobs at that commit's image, so the scheduled runs keep its format roots current (see [deploy/origin-catalogue.md](origin-catalogue.md), [deploy/graph-release.md](graph-release.md) and [deploy/search-catalogue.md](search-catalogue.md)). An image older than `4be674b7d` cannot open a graph release; [deploy/graph-release.md](graph-release.md) gives the rollback floor and the environment older images read.

### Frame1 conversion before the decode cap

`datasets-maintenance backfill-frame1` runs by hand in each environment before the first deploy whose image reads `DATASETS_FRAME1_DECODE_MAX_BYTES`, and again before that cap is lowered. From that image on, every serving read of a version whose stored frame is a frame1 document recorded above the cap (40,265,318 bytes at the default flat charge) refuses `over_ceiling` (`bytes`), and Presentation refuses it `missing_rendering`. A read prefers a canonical frame only while one serves, so a frame1 copy serves once the canonical copies beside it expire. The task selects every version with a frame1 copy no canonical copy outlives: a pinned copy with no pinned canonical copy, or a working copy, within retention or past it with its object still in the bucket (a read renews such a copy), with no pinned canonical copy and no working one stored at or after it. It gives each a canonical frame in the tier that outlives that copy, which the cap does not bound, and records the frame's hash as the version's `frame_sha256`. Presentation's card load prefers a canonical frame and refuses one of more than 250,000 rows while it reads a frame1 document of any row count, so the task leaves unconverted a version of more rows whose frame1 document the load reads (`dfo_apis.presentation.frames.admission.frame_refusal`), judged on the rows its record states or, for a version stating none, the rows its document holds, and that document keeps serving. It prices each document's decode from its recorded size before it reads it, against the job's one-holder ledger, which the job sizes from its own 6 GiB instance as the worker does (`DatasetsBuildSettings.single_holder_bytes`, 3,341 MiB at the defaults). So it converts every document past the serving cap whose decode fits the job, a 60 MB document among them, and leaves a document past that budget unread, so one large document never takes the job's memory. No read can serve such a version once the cap applies, so it blocks the deploy. It then records the hash of every other version holding a canonical frame and no hash, such as one an earlier run converted, so a repeat publish compares hashes without decoding the stored frame; it reads only a canonical frame whose rows a decode within the job's budget holds, and logs a larger one as failed. Last it records the StatVars of every version whose trace counts no observations, whose StatVars no analysis read recorded, and whose stored frame a read could serve, reading only the frame's `stat_var` column, so an analysis read of such a version takes its StatVars from records and never reads its frame for them. It reads only a version that records no more rows than the same bound. The working tier's lifecycle rule deletes objects by age, so an older frame1 object goes before a younger canonical one, but for the rule's asynchronous lag. No code writes frame1 documents, so once a verify on the new image reports zero no version can refuse, whenever the service moves.

Run it on the new image while the service still serves the old one. The maintenance job can run another image than the service: Terraform ignores the job's image (`lifecycle.ignore_changes` in `infra`'s `datasets_maintenance_job.tf`), and the deploy itself points the job at each new image before it stages the service. `gcloud run jobs execute` cannot override the image, so point the job at the new image, run the task, and point it back, since the job's Scheduler runs `sweep-export-claims` every five minutes on whatever image the job holds. The task reads and writes only `datasets.version_record`, `datasets.version_artifact`, `datasets.artifact_location`, `datasets.artifact_inventory`, `datasets.artifact_reference` and `datasets.version_stat_vars`, so it runs against the schema the old image serves once migration `0057_version_root_reads.sql`, which creates `datasets.version_stat_vars`, has run, unless the release migrates one of those tables. With the environment's values for the variables and `SHA` the commit to deploy:

```sh
IMAGE="$REGION-docker.pkg.dev/$PROJECT_ID/$AR_REPO/dfo-apis:$SHA"
docker buildx build --platform=linux/amd64 --build-arg="DFO_BUILD_COMMIT=$SHA" \
  --tag="$IMAGE" --push .
SERVING="$(gcloud run jobs describe "$JOB_DATASETS_MAINTENANCE" --region="$REGION" \
  --project="$PROJECT_ID" --format='value(template.template.containers[0].image)')"
gcloud run jobs update "$JOB_DATASETS_MAINTENANCE" --image="$IMAGE" \
  --region="$REGION" --project="$PROJECT_ID" --quiet
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=backfill-frame1,--dry-run
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=backfill-frame1
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=backfill-frame1,--verify
gcloud run jobs update "$JOB_DATASETS_MAINTENANCE" --image="$SERVING" \
  --region="$REGION" --project="$PROJECT_ID" --quiet
```

Deploy the commit, by merge or `workflow_dispatch`, only after the verify execution succeeds and its `datasets_frame1_backfill_verified` line reports `versions` 0, `unconvertible` 0, `hashless` 0 and `stat_vars_unrecorded` 0. Its `unpresentable`, `unhashable` and `stat_vars_unreadable` counts may stay above 0, since a read still serves those versions. An unconvertible version is repaired by hand before the deploy: convert its document on an instance with the memory its `decode_bytes` needs, or take the version down. The newest such line is the last verify's:

```sh
gcloud logging read --project="$PROJECT_ID" --limit=1 --format='value(jsonPayload)' \
  "resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"$JOB_DATASETS_MAINTENANCE\" AND jsonPayload.event=\"datasets_frame1_backfill_verified\""
```

The deploy builds the same tag again and points the job at it before the services move.

Each execution writes one JSON line per event to the job's logs, which Cloud Logging parses into `jsonPayload`. The dry run writes one `datasets_frame1_backfill_planned` line with the count of the versions it would convert, in all (`versions`) and by the copy that exposes each (`pinned`, `working`, `aged`), the `total_bytes`, `p50_bytes`, `p90_bytes` and `max_bytes` of those copies, the count of the versions whose decode passes the job's budget and it would leave unconverted (`unconvertible`), the count of those it would leave unconverted for the card load (`unpresentable`), the count of the other versions it would hash (`hashless`), and the count of the versions whose StatVars it would read and record (`stat_vars_unrecorded`), and changes nothing. A decode holds about ten times its document, so `max_bytes` times ten must fit the job's budget. The verify changes nothing. It writes one `ERROR` `datasets_frame1_backfill_unconverted` line per version still to convert, with its `subject_id`, `content_version`, `exposure`, `artifact_digest` and `size_bytes`, one `ERROR` `datasets_frame1_backfill_hashless` line per version still to hash that a run can hash, one `ERROR` `datasets_frame1_backfill_stat_vars_unrecorded` line per version whose StatVars are still to record, with its `subject_id`, `content_version`, `artifact_digest` and `rows`, one `ERROR` `datasets_frame1_backfill_unconvertible` line per version whose frame1 document no run decodes within the job's budget, with its `subject_id`, `content_version`, `exposure`, `artifact_digest`, `size_bytes`, `decode_bytes` and `budget_bytes`, one `WARNING` `datasets_frame1_backfill_unpresentable` line per version left unconverted for the card load, with its `subject_id`, `content_version`, `exposure`, `artifact_digest`, `rows` and `max_rows`, one `WARNING` `datasets_frame1_backfill_unhashable` line per version no run can hash, and one `WARNING` `datasets_frame1_backfill_stat_vars_unreadable` line per version whose StatVars no run can record. Each of the last two names its `subject_id`, `content_version`, `artifact_digest`, `rows` and `max_rows`, and a `reason`: `object_missing` when no stored copy a read could serve has its object in its bucket, and `past_decode_bound` when the version's record states more rows than a decode within the job's budget holds. It then writes one `datasets_frame1_backfill_verified` line with the same counts as the dry run, `unconvertible`, `unpresentable`, `unhashable` and `stat_vars_unreadable`, and exits 1 when `versions`, `unconvertible`, `hashless` or `stat_vars_unrecorded` is above 0, so `gcloud run jobs execute --wait` fails. The warnings do not fail it, since no run changes those versions and a read still serves them. The run skips the same versions with the same lines. It writes one `datasets_frame1_backfilled` line with the `converted`, `unconvertible`, `unpresentable`, `hashed`, `stat_vars_recorded`, `unhashable`, `stat_vars_unreadable` and `failed` counts and one `datasets_frame1_backfill_failed` line per version it cannot convert, hash or record StatVars for, its `step` `convert`, `hash` or `stat_vars`, and exits 1 when any failed or is unconvertible, so a run exits 0 whenever the verify would pass. Rerun the task and the verify until the verify exits 0; a version that keeps failing needs its `datasets_frame1_backfill_failed` line read and repaired by hand before the deploy. A rerun converts only the versions left. Rolling back after the run is safe: an older image reads a canonical frame before a frame1 document.

### Worker memory before the 2,000,000-row fold ceiling

The infra change that runs the worker service and the maintenance job at 6 GiB (`infra/stacks/apis/datasets_worker.tf` and `infra/stacks/apis/datasets_maintenance_job.tf` in the `infra` repository) reaches an environment before the first apis image whose `DATASETS_WORKER_GROUPBY_FOLD_MAX_ROWS` defaults to 2,000,000. That image sizes their one-holder ledger at 3,341 MiB, the larger of a 2,000,000-row fold and a move facts refill of such a version, which beside the worker's idle 1,190 MiB comes to 4,531 MiB. That fits 6,144 MiB, and 4,531 MiB exceeds 4,096 MiB, so at 4 GiB the worker's largest holder takes the instance past its memory. The image checks this at start: the worker, and a maintenance task that sizes its ledger, read the memory limit, the cgroup limit lowered to `/proc/meminfo`'s `MemTotal` where that is smaller, and refuse to start when the ledger and `DATASETS_PROCESS_IDLE_BYTES` (1,190 MiB) pass it, so a 4 GiB worker revision fails at start, before its largest fold can run it out of memory. `DATASETS_ALLOW_LEDGER_PAST_MEMORY=1` starts it anyway. Check the memory both run at in the environment (`gcloud run services describe` for the worker service, `gcloud run jobs describe` for the maintenance job) before promoting the image there.

### Rollback floor for account callers

An image older than the one that accepts account callers (`feat(caller): accept an account caller from the website`) breaks once the website names a caller made with an API key as `user:<digest>`, in two ways that start at different times:

- From the moment the website sends `user:` callers, its caller check answers 400 `request_invalid` to every write that names its caller with `resolve_caller`: a pin, an export prepare that mints a new export, a share create, replace or snapshot conversion, and a card create or revise. Reads and repeat exports are served as before. Analysis calls are served, but every `user:` caller counts under one shared concurrency share (`_caller_share_key` maps the refused header to `unresolved`), so a few concurrent analyses can draw 429 `caller_over_share`.
- Once a `user:` pin principal exists, its `settle`, which a dispatched rollback runs after the services move, rewrites every pin principal that is neither a `secret-sha256:` label, an `ip:` key nor a `conversation:` key into a hash label, as if it were a raw secret (an image older than `cf209a1e0` rewrites `conversation:` pins too). Each `user:` pin then stops matching its account's repeat pins, and the rewrite runs in one committed transaction with nothing to undo it from.

So no dispatched rollback may reach such an image while the website sends `user:` callers or a `user:` pin exists. If an older image is needed anyway, first set `API_KEYS_ENABLED=false` on the website and roll it onto a new revision, so it names every caller `ip:` again. Then move the services and the scheduled jobs to the older commit's image by hand, without dispatching it, so its `settle` never runs:

```sh
IMAGE="$REGION-docker.pkg.dev/$PROJECT_ID/$AR_REPO/dfo-apis:$OLDER_SHA"
gcloud run services update "$SERVICE_WORKER" --image="$IMAGE" --region="$REGION" --project="$PROJECT_ID" --quiet
gcloud run services update "$SERVICE_APIS" --image="$IMAGE" --region="$REGION" --project="$PROJECT_ID" --quiet
SERVICE="$SERVICE_APIS" REGION="$REGION" PROJECT_ID="$PROJECT_ID" \
  JOBS="$JOB_ORIGIN_CATALOGUE $JOB_GRAPH_RELEASE $JOB_SEARCH_CATALOGUE" \
  .github/scripts/deploy_reconcile.sh
```

The last command points the three scheduled jobs at the digest the older revision serves, which Cloud Run records for the service. Setting a job by tag (`dfo-apis:$OLDER_SHA`) would leave an image string that never equals the serving digest, so the next push to the branch would see the job behind, deploy, and undo the rollback. Run the script from a checkout of this repository after the traffic move, so the serving revision is the older one. The recipe moves the worker, then the apis service, then all three scheduled jobs after the traffic move. A dispatch moves the graph release and search catalogue jobs before the services and the origin catalogue job after them; both end with the worker and the scheduled jobs on the apis service's image. The datasets maintenance job and the two migration jobs stay on the newer image: the maintenance job's scheduled tasks run there as they do between a deploy's steps, and leaving it there is what keeps the older `settle` from ever running. The recipe skips the dispatch's candidate job steps and relies on the older format roots still holding their last build (see [deploy/origin-catalogue.md](origin-catalogue.md) and [deploy/graph-release.md](graph-release.md)). Dispatch the current commit again before turning keys back on.

## Datasets v2 operator tasks

Each task below is a `datasets-maintenance` subcommand run as the maintenance Cloud Run job. `src/dfo_apis/maintenance/cli.py` documents every argument, output line and exit status.

### Answer memo and the mixer

With `DFO_GRAPH_GENERATION_FOLLOWS_RELEASE=true` and `DFO_V2_ANSWER_MEMO=true`, Search admits and publishes answer-memo entries only while the live mixer serves the bound release's `dc_serving_revision` alone. Search reads the mixer's revision from the Cloud Run Admin API through `DFO_GRAPH_GENERATION_SERVICE`, refreshes it at most once a minute while memo requests arrive, and trusts a read for at most 300 seconds. An unknown read, split traffic or another revision turns the memo off for those requests until a read matches, and the requests still resolve live. A fixed `DFO_GRAPH_GENERATION` token never matches, so set `DFO_GRAPH_GENERATION_SERVICE` before turning both settings on. The conversion catalogue reloads after a release swap commits.

### Takedown

`admin takedown cv_... --reason TEXT` runs under an operator identity with `storage.objectAdmin` on both datasets buckets. It withdraws the version and every version derived from it, tombstones every registered and listed name in both buckets, and writes each version's purge row in the same run, exiting 0 with `state` `purged`. Exit 3 means a check after the tombstones found a live object, and exit 1 a listing or write that failed; a second run retries both. The `datasets_version_taken_down` line counts `tombstoned_objects` and `failed_writes`, and lists in `soft_deleted_pinned` the pinned objects a tombstone replaced, whose old generations stay in soft delete until the bucket's hard-delete time, and no operator action removes them sooner. A tombstone does not destroy bytes. Soft delete keeps a replaced generation, and a withdrawn version's bytes can be restored for 90 days; this is accepted.

A run cut short leaves the versions it reached withdrawn, and `recover` withdraws the rest of the tree.

### Identity map

`admin prove-ops SNAPSHOT` proves each stored recipe of an `ops_` reference against the version 2 datasets its roots map to, and needs each root's `spec_` mapping and a head built under the serving release. It writes one `datasets.ops_proof` row per normal form, building nothing. `--dry-run` counts the recipes and writes nothing.

`admin load-id-map REPORT SNAPSHOT` maps only an old id whose every reference the rehearsal report marks `publishable` with one target. It refuses a report whose `snapshot_sha256` differs from the snapshot's SHA-256. A `spec_` id maps once its version 1 definition imports to the target. An `ops_` id maps only from a `datasets.ops_proof` row, and one with no proof counts as `unproven` on the `datasets_id_map_loaded` line, which exits 1.

Both commands run with identity version 2 on, and each needs the other's output, so the load runs twice:

1. `admin load-id-map` maps the `spec_` ids. Every `ops_` id counts as `unproven` and the run exits 1; that is expected on this pass.
1. Build the root heads of the `ops_` recipes under the serving release.
1. `admin prove-ops` proves the recipes and writes the `ops_proof` rows.
1. `admin load-id-map` again maps the `ops_` ids from those rows. It writes nothing for an id already mapped, and exits 0 once none is `unproven`.

### Cited frames

`admin cited-frames-gate --ai-bucket BUCKET --conversation-export NAME --sha256 HEX` writes nothing and classes every pair of live pins, live references and `ai`'s conversation export. It refuses an export whose bytes do not hash to `HEX`, whose pair count differs from its lines, or that is more than 24 hours old. A pair passes as `kept`, `imported` or `v2_version`. It is excluded by rule as `derived_frame`, `revoked`, `dataset_unmapped` or `holder_gone`, or, when no pin with a live holder and no live reference names it, as `requested_only` (only a card's write requested it), `never_served` or `aged_out` (no v1 location is servable today). Any other class fails. The gate writes one `datasets_cited_frame_failing` line per failing pair and exits 0 only when every pair passes or is excluded.

At the cutover, run these in order: set the `ai` buckets read-only, so no pin or reference appears after the export; export the conversations and note the file's SHA-256; run the gate with that export inside its 24-hour limit. The buckets stay read-only until the gate exits 0.

`admin backfill-cited-frames` takes the same arguments and runs after `admin migrate-pins`. It classes each pair as the gate does, acts on the pairs it can repair, and classes them again, so each pair ends in the class the gate gives it. A pair a live holder's pin cites is kept from the copy `ai` keeps (`backfilled`), unless `migrate-pins` can keep it from apis' own pinned copy (`pinned_in_apis`). Any other pair with no servable version is `imported`: its Parquet and CSV go to the working bucket, with an unkept version row expiring in 30 days, its file jobs and a `pinned_version_map` row, so a later chart write keeps it. An expired import is imported again, and an unexpired import that lost an object has it `placed_again`. A pair a live reference names takes none of the export's exclusions. Each pair is reported with its action and its final class on the `datasets_cited_frame_skipped` line when the class fails or the action was refused, and the `datasets_cited_frames_backfilled` line counts both. The command exits 1 when any final class fails the gate or any action raised. A refused `keep_in_flight` clears on a rerun once the keep copying that version ends. `kept_expired` is a kept version whose last `hold` ended more than 30 days ago, which the daily delete removes, and the pair fails until a component keeps that version again. `withdrawn` is a version taken down while the pair's v1 record is not revoked, a state takedown does not leave, so it is read by hand. `--dry-run` names the action each pair would take beside the class it has now, and writes nothing.

### recover and age-operations

`recover` runs every five minutes once `datasets_recover_schedule_enabled` is on in `infra`. It checks each withdrawal with no purge row and writes a `datasets_withdrawals_unpurged` warning naming the versions whose objects are not yet tombstones, until an operator reruns `admin takedown` for each. The line becomes an `ERROR` listing the versions as `overdue` once one was withdrawn more than 24 hours ago. A live object under a version purged in the last 24 hours goes on a `datasets_withdrawn_objects_found` `ERROR` line, and a v1 revocation of a pair kept as a v2 version that has no withdrawal on a `datasets_revoked_pins_unwithdrawn` `ERROR` line; `admin takedown` of the version clears both.

`age-operations` runs daily. Beside the operation and memo rows, it deletes the object name registrations (`datasets.version_write`) of every `cv_` with no version row and no withdrawal of it or an input once they are older than the working bucket's 30-day lifecycle and a run's 25-minute deadline, and the registering attempt no longer holds its job's claim.

## Workload Identity Federation & Authentication

Deployments authenticate to Google Cloud using GitHub Actions OIDC tokens exchanged via a Workload Identity Pool.

### Identity Flow

1. GitHub Actions requests an OIDC token matching the configured `WIF_PROVIDER` audience.
1. Google Cloud STS validates token claims against provider attribute mappings and conditions.
1. The workflow impersonates the deployer service account (`WIF_SA`) to obtain a short-lived Google Cloud access token.
1. The access token authorizes Docker pushes to Artifact Registry and Cloud Run service updates.

### Deployment Branch Policies

The Workload Identity binding maps access to `repo:DevelopmentFinanceObservatory/apis:environment:dev` in dev and to `repo:DevelopmentFinanceObservatory/apis:environment:production` in production. GitHub restricts token minting through each environment's deployment branch policy (`dev` and `main`). Workflows from unauthorised branches fail before authentication.

## GitHub Variables & Secrets

Configuration values map to GitHub Environment secrets and variables:

| Name                             | Scope       | Type     | Description                                                                                                                                                                                                         | Source                       |
| :------------------------------- | :---------- | :------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :--------------------------- |
| `WIF_PROVIDER`                   | Environment | Secret   | Full path of the Workload Identity Provider resource.                                                                                                                                                               | `just handoff apis` in infra |
| `WIF_SA`                         | Environment | Secret   | Email address of the deployer service account.                                                                                                                                                                      | `just handoff apis` in infra |
| `PROJECT_ID`                     | Environment | Variable | Google Cloud project ID (`dev-fin-observatory` in dev).                                                                                                                                                             | `just handoff apis` in infra |
| `REGION`                         | Environment | Variable | Google Cloud region (`northamerica-northeast1` in dev, `europe-west1` in production).                                                                                                                               | `just handoff apis` in infra |
| `AR_REPO`                        | Environment | Variable | Artifact Registry repository name (`datacommons` in dev).                                                                                                                                                           | `just handoff apis` in infra |
| `SERVICE_APIS`                   | Environment | Variable | Cloud Run apis service name.                                                                                                                                                                                        | `just handoff apis` in infra |
| `SERVICE_WORKER`                 | Environment | Variable | Cloud Run datasets worker service name (`dfo-dev-datasets-worker` in dev), the async operations worker `google_cloud_run_v2_service.datasets_worker` provisions.                                                    | `just handoff apis` in infra |
| `JOB_DATASETS_MIGRATE`           | Environment | Variable | Cloud Run Job that applies the datasets migrations (`dfo-dev-datasets-migrate` in dev).                                                                                                                             | `just handoff apis` in infra |
| `JOB_PRESENTATION_MIGRATE`       | Environment | Variable | Cloud Run Job that applies the presentation migrations (`dfo-dev-presentation-migrate` in dev).                                                                                                                     | `just handoff apis` in infra |
| `JOB_DATASETS_MAINTENANCE`       | Environment | Variable | Cloud Run Job that runs the `datasets-maintenance` tasks: the reconciliation sweep, aging terminal operations, and the deploy's settle, warning rewrite, warning backfill and description backfill.                 | `just handoff apis` in infra |
| `JOB_ORIGIN_CATALOGUE`           | Environment | Variable | Cloud Run Job that builds and verifies the origin catalogue (`dfo-dev-origin-catalogue` in dev).                                                                                                                    | `just handoff apis` in infra |
| `JOB_ORIGIN_CATALOGUE_CANDIDATE` | Environment | Variable | Unscheduled Cloud Run Job with the origin catalogue job's template, environment, service account and task timeout, which the deploy points at the new image to verify and build the catalogue before traffic moves. | `just handoff apis` in infra |
| `JOB_SEARCH_CATALOGUE`           | Environment | Variable | Cloud Run Job that builds the search catalogue (`dfo-dev-search-catalogue` in dev).                                                                                                                                 | `just handoff apis` in infra |
| `JOB_GRAPH_RELEASE`              | Environment | Variable | Cloud Run Job that builds and publishes the graph release (`dfo-dev-graph-release` in dev).                                                                                                                         | `just handoff apis` in infra |

Every environment variable lives in both the `dev` and `production` GitHub Environments under the same name. In infra, `just handoff apis` sets every environment variable and secret on `dev`, and `just ENV=dfo-prod handoff apis` sets them on `production`.

## Container Build & Image Naming

### Registry Target

Artifact Registry images use the commit SHA tag:

```text
${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/dfo-apis:<commit-sha>
```

### Dependency resolution

The image builds the six spec-kit distributions from the API workspace.

The runtime container uses `debian:bookworm-slim` with installed CA certificates and runs as an unprivileged `app` user (`UID 1000`) on port `8080`.

## Infrastructure & Persistence Boundary

`apis` and `infra` divide deployment responsibilities:

### Infrastructure (`infra`)

- Manages Cloud Run service concurrency, CPU and memory limits, ingress settings, and environment variables.
- Configures `lifecycle { ignore_changes = [template[0].spec[0].containers[0].image] }` in Terraform to preserve deployment image updates during Terraform applies.
- Provisions Cloud SQL PostgreSQL instances, private VPC peering, databases, and IAM database users.
- Grants the deployer service account `roles/run.developer`, `roles/artifactregistry.writer`, and `roles/iam.serviceAccountUser`, plus `roles/run.invoker` on the apis service and `roles/iam.serviceAccountOpenIdTokenCreator` on itself for the probe step. `roles/run.developer` on the service covers the tagged deploy and the traffic update.

### Application (`apis`)

- Builds, tests, warms ResolveKit SQLite caches, and pushes container images.
- Updates Cloud Run revisions using `gcloud run services update --image=...` after CI checks pass.
- Ships migration DDL under `src/dfo_apis/stores/database/migrations/` and `src/dfo_apis/presentation/store/migrations/`; the deploy workflow drives both migration jobs on every deploy (documented in [deploy/postgres.md](postgres.md)).
