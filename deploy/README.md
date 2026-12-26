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

## Continuous Deployment (`deploy.yml`)

`.github/workflows/deploy.yml` holds the deploy steps. Three callers choose the triggers and the GitHub Environment, so dev, v2 and production run the same steps against the names their environment's variables hold:

- `deploy-dev.yml` runs in the `dev` environment, after each successful CI run on `dev` and on `workflow_dispatch`.
- `deploy-v2.yml` waits for CI on a push to `v2` and deploys in the `v2` environment. A `workflow_dispatch` from `v2` with `target_sha` rolls back to that commit (see [Roll back](#roll-back)).
- `deploy-prod.yml` runs in the `production` environment, on a push to `main` and on `workflow_dispatch`.

Two settings outside this repository bind each environment to its branch, so a run from any other branch cannot deploy, whatever its own `deploy.yml` says. Each GitHub Environment's deployment-branch rule admits one branch: `dev` admits `dev`, `production` admits `main` and `v2` admits `v2` (custom branch policies in the repository's environment settings). The deployer's Workload Identity binding admits a job only on that branch under that Environment. In `infra`, `infra/stacks/foundation/main.tf` binds `dfo-apis-deployer` on `attribute.repo_env_ref` to `<repository id>:<environment>:refs/heads/<branch>`, with the branch from `deploy_branch` in `infra/dfo-dev/foundation/env.auto.tfvars` (`dev`) and `infra/dfo-prod/foundation/env.auto.tfvars` (`main`). On `infra`'s `v2` branch, `infra/dfo-v2/deploy-identity/main.tf` admits only `refs/heads/v2`, the `v2` Environment, push and dispatch events, and `deploy-v2.yml` calling `deploy.yml` at that ref. Inside the workflow, "Resolve the commit to deploy" also refuses a dispatched commit, `target_sha` or the dispatched tip, that is not on the environment's branch. It guards against a mistyped commit, and it binds only refs whose workflow carries it.

On a `workflow_run` trigger the workflow resolves the triggering branch's current tip as its deploy target rather than trusting the commit that triggered it. When that tip is the triggering run's own commit, this run's CI success already proves it green; otherwise the workflow queries the GitHub API for CI's newest run against the tip and proceeds only when it is `completed`/`success`, emitting a notice and deploying nothing otherwise. On a push or a dispatch the target is the commit the run is for, unless a rollback dispatch names `target_sha`: that commit is the target once the GitHub API's compare finds it an ancestor of the dispatched commit, and a `target_sha` without **rollback** is refused unless it is the dispatched commit. The checkout is the target, and every script the steps run comes from the dispatched commit, so a rollback runs the reviewed steps and scripts of the newer commit. The workflow then asks whether the revision serving the apis service runs the target's code. A revision records its image by digest, so the serving commit comes from the service template, which describes the latest created revision, and it is the serving commit only in the state a finished deploy leaves: traffic follows a ready latest revision and no revision carries the `candidate` tag. In that state the commit is diffed against the target over `src/`, `packages/`, `contract/identity-v2/definition.schema.json`, `pyproject.toml`, `uv.lock`, `.python-version`, `Dockerfile`, `.dockerignore`, `log-config.json`, `scripts/warm_resolvekit_cache.py`, and the shared, dev, production and v2 deploy workflows, and a target identical to it, or one whose diff over those paths is empty, skips every later step. Any other state (a deploy that stopped part-way, a revision that never started, traffic moved by hand) is unknown, and the target deploys. A serving image tag the checkout doesn't recognise as a commit deploys, since its inputs can't be compared. On `workflow_dispatch`, the workflow still reads the service so an unreadable service fails loudly, and deploys the dispatched commit whatever the diff, so a dispatch can force a redeploy or a rollback. See `.github/scripts/deploy_decide.sh` for the exact decision.

Each caller has its own concurrency group (`deploy-dev`, `deploy-v2`, `deploy-production`) with `queue: max`, so a run queued behind one already in progress waits rather than getting cancelled, and every queued run executes in turn: a `workflow_run` queued behind another deploy resolves `dev`'s tip for itself when its turn comes, and a queued `workflow_dispatch` still deploys the commit it was dispatched from.

### Workflow Stages

1. Resolves the deploy target: the branch's current tip on a `workflow_run` trigger, confirmed
   green through the triggering run itself or a GitHub API query; a rollback dispatch's
   `target_sha`, an ancestor of the dispatched commit; the pushed or dispatched commit
   otherwise.
1. Checks that every variable in the table below is set, apart from the one marked optional, before any build or job runs.
1. On a rollback, refuses a target whose tree has no `packages/dfo-data-tools/src/dfo_data_tools`, with `rollback_target_layout`, before the run logs in or changes anything. The catalogue and graph release steps run their modules from that package, so such a target takes the manual route in [Roll back a target without dfo_data_tools](#roll-back-a-target-without-dfo_data_tools).
1. Authenticates to Google Cloud via Workload Identity Federation (WIF) using short-lived OIDC
   tokens.
1. Reads the apis service and decides whether the target needs a deploy (`.github/scripts/deploy_decide.sh`). A service that a finished deploy left serving the target's code needs none, unless one of the scheduled `JOB_ORIGIN_CATALOGUE`, `JOB_GRAPH_RELEASE` and `JOB_SEARCH_CATALOGUE`, or `JOB_DATASETS_REFERENCE_GATE` when the environment sets it, runs another image than the serving revision's. A run that stopped or failed after the traffic move leaves a job behind, and a run whose runner was lost before the traffic move, after the graph release and search catalogue jobs moved, leaves those two ahead.
1. Points each of `JOB_ORIGIN_CATALOGUE`, `JOB_GRAPH_RELEASE` and `JOB_SEARCH_CATALOGUE` at the image of the revisions `status.traffic` gives more than 0 percent, when it runs another (`.github/scripts/deploy_reconcile.sh`), before anything else moves. A job writes only its own image's format root, so this keeps the scheduled jobs refreshing the roots the serving revision reads, even when the run stops early. Traffic split across revisions running different images has no one serving image, and the step warns and leaves every job as it is.
1. On a rollback, runs the compatibility check in the image the apis service serves against the target's migration manifest, before the build (`.github/scripts/deploy_compatibility.sh`, see [Compatibility check](#compatibility-check)). A refusal costs no build.
1. Builds the container image with BuildKit secrets and pushes it to Artifact Registry, when
   the decision is to deploy.
1. Reads the pushed image index's digest and its linux/amd64 manifest's, while the registry
   login is fresh, for the stage step's image check.
1. On a deploy, runs the compatibility check in the new image against the serving image's migration manifest, before either migration runs (see [Compatibility check](#compatibility-check)). A rollback skips it.
1. On a deploy, points `JOB_DATASETS_MIGRATE` at the new image with its `up` args, in a step of its own, then executes it with `--wait`, running `up`. A rollback runs neither migration job. A deploy that applies `1016_v2_id_map_pinned_move.sql` or `1017_v2_version_write.sql` (the first v2 deploy that reaches them, and the train's dev and production deploys) starts only after an operator has paused the maintenance schedules by hand, since the workflow pauses no schedule and `1017` drops `withdrawal_purge.writer_deadline`, which an earlier image's purge insert names. The schedules are `<namespace>-datasets-sweep`, `-age-operations`, `-render-ahead`, `-sweep-export-claims` and, where it exists, `-recover`, with `<namespace>` `dfo-dev`, `dfo-prod` or `dfo-v2`; pause each with `gcloud scheduler jobs pause <namespace>-datasets-<task> --location=<region> --project=<project>` and let any running execution of `JOB_DATASETS_MAINTENANCE` end. Once the run's step "Move traffic to the candidate revision" has succeeded, resume each with `gcloud scheduler jobs resume <namespace>-datasets-<task> --location=<region> --project=<project>`. A run that fails or is cancelled before that step returns the maintenance job to the serving image, so the schedules stay paused until a deploy passes the traffic move. On v2 the Terraform apply of `infra/dfo-v2/apis`, which sets each schedule's `paused`, also resumes them; on dev and production a Terraform apply leaves a paused schedule paused.
1. On a deploy, points `JOB_PRESENTATION_MIGRATE` at the new image and executes it with `--wait`, the same way.
1. On a dev or production deploy, points `JOB_DATASETS_MAINTENANCE` at the new image. On v2 and on every rollback this waits for the worker step. Cloud Scheduler runs its `datasets-maintenance` tasks.
1. Points `JOB_ORIGIN_CATALOGUE_CANDIDATE`, an unscheduled copy of the origin catalogue job, at the new image. The scheduled `JOB_ORIGIN_CATALOGUE` stays on the serving image until traffic moves (see [deploy/origin-catalogue.md](origin-catalogue.md)).
1. Starts two checks together and waits for both (`.github/scripts/cloud_run_job.sh`, step "Check the held ids and the origin catalogue"). On a deploy, `python -m dfo_apis.stores.specs.held_digests` runs as an execution of `JOB_DATASETS_MIGRATE`. Stale held ids warn, and any other failure stops the run after both migrations have applied. A rollback skips that check. `python -m dfo_data_tools.indexes.origin_catalogue.build.verify`, on `JOB_ORIGIN_CATALOGUE_CANDIDATE`, reports whether a published origin catalogue loads in the new image. A check that did not start, finish or report an exit code counts as failed.
1. Only when the origin catalogue check failed, executes the build job (`python -m dfo_data_tools.indexes.origin_catalogue.build.job`) on the candidate job and verifies again. A failed build or second verify stops the run before either service, the scheduled job, the graph release job or the search catalogue job moves onto the new image (see [deploy/origin-catalogue.md](origin-catalogue.md)'s "Deploy order" section).
1. Points `JOB_GRAPH_RELEASE` and `JOB_SEARCH_CATALOGUE` at the new image, by its linux/amd64 manifest's digest, so the graph release job's scheduled ticks, and the search catalogue runs a release publish starts, use the new code. Both move only at this point, so no tick on the new image runs before the origin catalogue it reads is published.
1. Starts two more checks together and waits for both (step "Check the graph release and the search catalogue"): `python -m dfo_data_tools.release.jobs.verify` on `JOB_GRAPH_RELEASE` and `python -m search.catalogue.verify` on `JOB_SEARCH_CATALOGUE`.
1. Only when the graph release check failed, executes one build on `JOB_GRAPH_RELEASE` and verifies again. A failed build or second verify stops the run before either service moves onto the new image, and the last step returns the job to the serving image (see [deploy/graph-release.md](graph-release.md)).
1. Starts `JOB_SEARCH_CATALOGUE` on the new image. Its build key includes the image's commit, so the run builds the catalogue in about 90 seconds, or exits at once when the image's format root already carries its key. When the origin catalogue, graph release and search catalogue checks all passed, the deploy goes on while the build runs, and the new revision can serve the previous commit's example sentences until its next look at the catalogue. Otherwise the step waits for the build and stops the run unless verify finds a loadable build, because the candidate revision loads the catalogue as it starts and `GET /api/search/catalogue` would answer 503 until its next look, up to 300 seconds later.
1. On a rollback, runs the compatibility check a second time, in the image the migration jobs hold, against the store as that image left it while the target built. It runs before the stage, since the staged revision's startup queues the datasets move facts sweep, an operation row and a Cloud Task, and so writes to the store.
1. Stages the new apis revision (`SERVICE_APIS`) with `gcloud run services update --no-traffic`, which pins traffic to the revision serving until then, reads the revision the update created, and fails unless that revision runs the image the build pushed (the index's digest or its linux/amd64 manifest's, since a revision records its image by digest). It then tags the revision `candidate` with `gcloud run services update-traffic --update-tags` and records its name. The revision takes no traffic and has a tagged URL of its own, and the steps after it act on that name alone. Tagging through `update-traffic` leaves the template revision unnamed. `--tag` on the update would name it, and the infra repository's Terraform would clear that name, creating a revision, on every later apply.
1. Probes the named revision at the URL of its `candidate` tag (`.github/scripts/deploy_warm.sh`). It mints an ID token for the service URL as the deployer, decodes the token's `aud` claim and fails unless it is the service URL that describe returned, and calls `/api/skills`, `/api/graph/schema` and `/api/graph/schema/terms/un_system`, whose handlers wait on the skills index, the schema document and the UN terms body that the revision builds beside serving, and `POST /api/search/stated-scope`. When the staged revision mounts the v2 service, the first call is `GET /v2` in place of `/api/skills`, and it must answer 200 in every environment, so a revision whose v2 service document is broken never takes traffic. The probe reads `DFO_V2_MOUNT_SERVICE` from the revision as the app reads it (`.github/scripts/revision_flag.py`): the name in any case, and on when the value, stripped and lowercased, is `1` or `true`, in the serving container, the only one or the one that declares a port. A value from a secret, entries that disagree, or no single serving container is an error, and so is a revision whose environment cannot be read. With the mount on, a probe that cannot read `/v2`, for want of a service URL, a token or an authorised answer, is an error in every environment. With the mount off the probe never reads `/v2`. Cloud Run throttles the CPU of an instance with no request in flight, so without these calls the builds stall until the first readers pay for them. Each call logs its HTTP status, so a 401 or 403 after a matching `aud` shows that Cloud Run refused the token on the tagged URL or the deployer lacks `roles/run.invoker`. Each route retries a 502, 503, 504 or 429, or no answer, for up to 300 seconds of its own. A route that never answers at all within its deadline is an error everywhere and ends the probe. A 404 with `cause.code` `origin_not_served` from the UN terms route (a deployment with `ORIGIN_CATALOGUE_UN_SYSTEM_ENABLED` off) skips that route with a log line. Any other status is an error, and so is a revision with no tagged URL. On `dev`, with the mount off, a route still slow at its deadline, a 401 or 403, or an unreadable service URL or token warns. In `production` and `v2` (`REQUIRE_PROBE`) each of those is an error. Every route that runs must answer 200 before traffic moves.
1. Fails the deploy unless the probe status lets traffic move: `warm` everywhere, and on `dev` also `slow`, `forbidden` or `unavailable`, which a revision that mounts the v2 service never ends as. The previous revision still serves. The scheduled origin catalogue job and, on v2 and on a rollback, maintenance still use the serving image. The last step returns every job the run moved to the serving image.
1. Waits for the search catalogue build, then executes `JOB_SEARCH_CATALOGUE` with its args overridden to `-m search.catalogue.verify`, confirming a loadable build of the graph release the new image serves is published at the new image's format root, which the catalogue format and the graph release format key. A failed build warns and verify decides. When verify finds a build of another release, the step runs the job and verify again, up to two more rounds. Any other failure stops the run before the worker and traffic move, and the last step returns the job to the serving image (see [deploy/search-catalogue.md](search-catalogue.md)).
1. On a rollback, runs the compatibility check a third time, after the warm probe and the search catalogue verify, and before the worker, the maintenance job and traffic move, so nothing that writes to a store or serves a caller runs the target before a check approves it. A refusal stops the run there, and the return step points every job back at the serving image. A deploy keeps the same order, since its worker has no reason to move earlier.
1. Updates the datasets worker service revision (`SERVICE_WORKER`, the async operations worker) using `gcloud run services update`, after pointing `JOB_DATASETS_MAINTENANCE` at the new image on v2 and on a rollback. The probe calls no route that enqueues an operation or reaches the worker, so the worker moves only once the probe passes, and a failed probe leaves it on the serving image.
1. Moves all traffic to the probed revision by name with `gcloud run services update-traffic --to-revisions=<revision>=100`.
1. Points `JOB_ORIGIN_CATALOGUE`, `JOB_GRAPH_RELEASE` and `JOB_SEARCH_CATALOGUE` at the staged revision's image, the string the revision records, so their scheduled runs refresh the format roots the apis service reads from this point on. A job writes only its own image's format root, so the origin catalogue job moves only once traffic has moved. The graph release and search catalogue jobs already run the new image by its manifest digest, and this update leaves them on the revision's own string, so a finished deploy ends every scheduled job on the image string the decide step compares with the serving revision's. When the environment sets `JOB_DATASETS_REFERENCE_GATE`, the step then points the reference gate job at the same string, image only, so the recipe gate that an `ai` release from before `/v2` executes on its deploy runs the code that serves, on a rollback too. No step of the deploy executes that job, so a rollback target whose image lacks `datasets-maintenance reference-gate` still deploys, and the gate refuses at dfo-ai's deploy. The step continues on error, so a failure lets the steps after it run and fails the run at the end.
1. Executes `JOB_DATASETS_MAINTENANCE` with `--args=settle --wait`, repeating the data statements of the migrations over rows the previous image wrote between the migration job and the service move.
1. Executes `JOB_DATASETS_MAINTENANCE` with `--args=rewrite-warnings --wait`, rewriting the stored warnings that name refs in an old shape, in the `warnings` column and in `immutable_body`, each from its own value, touching only the rows the rewrite changes. It scans `version_record` on every run, 500 rows by key to a transaction, so a failed run keeps the pages it committed, and the next run, which scans from the start, finds only the rows still in an old shape. It leaves the member sentences and any warning the rewrite cannot parse, which stays as stored, and logs the rows it rewrote. The next step's summary counts the rows still in an old shape. The step continues on error, so a failure lets the steps after it run and fails the run at the end.
1. Executes `JOB_DATASETS_MAINTENANCE` with `--args=backfill-warnings --wait`, rewriting each stored `coverage_below_scope` warning that still names members in the old member sentence, the one old shape `rewrite-warnings` leaves, since splitting its members needs graph reads. The step fails when a row failed for a cause a retry can clear, lost to a concurrent write, or was left when the task's 45-minute budget ran out; the next deploy carries on from the rows that remain. A row whose rewrite fails with a defect is logged as one ERROR line, is selected again by the next run and fails the step on every deploy until the code is fixed. A row refused for good is logged as one WARNING line on every run and sets no exit code. The summary line counts the rows still holding any old shape, `legacy_warning_refs`, which sets no exit code; a count that fails or runs past 25 s, five sixths of the store's 30-second socket bound, is logged at ERROR with a null count and sets no exit code either. The step continues on error, so a failure lets the steps after it run and fails the run at the end.
1. Executes `JOB_DATASETS_MAINTENANCE` with `--args=backfill-descriptions --wait`, writing a description record for every version row that holds none, including those the previous image wrote before the service move. A version it cannot backfill is logged as one ERROR line and tried again on the next deploy that moves the apis service to a new image or on a `workflow_dispatch` run, as is a collapse whose base holds no record; a re-run of a finished release runs no step. The step fails when the run read no version and met a failure a retry can clear (an unreachable store, a timeout or an overload), so a run in which every version failed for good exits 0 and logs each one.
1. Makes traffic follow the latest revision again and removes the `candidate` tag, in one `gcloud run services update-traffic --to-latest --remove-tags=candidate`, so a revision `infra` creates for a configuration change serves at once.
1. Fails the run unless traffic follows the latest revision at 100 percent and that revision runs the released image. An `infra` apply that updates the apis service sends the traffic and image its plan refreshed, so one that overlaps the deploy can pin traffic again or put the previous image back, and the check reports it and leaves traffic as it found it. A revision `infra` creates for a configuration change after the move runs the released image and passes.
1. Fails the run when the scheduled jobs' update or either warning step failed, naming each one that did. All three continue on error, so the description backfill, whose records read series statistics that leave the working tier, the follow step and the release check run first. Traffic then follows the latest revision without the `candidate` tag. After a failed warning step a rerun of the same commit deploys nothing, and the next deploy or a `workflow_dispatch` run runs the warning steps again from the rows that remain. After a failed scheduled jobs update a job runs another image than the serving one, so a rerun of the same commit deploys and points a scheduled job at the serving image first, and the reference gate job after its own traffic move.
1. After a failure in settle, the description backfill or the step that makes traffic follow the latest revision again, makes traffic follow the latest revision with `gcloud run services update-traffic --to-latest`, keeping the `candidate` tag so the next run deploys. A failed scheduled jobs update or warning step fails the run only after the follow step succeeded, so it does not trigger this step. A cancelled run skips this step, since the cancellation can land before Cloud Run received the traffic move, and following the latest revision would then serve the candidate while the scheduled job writes the previous format root. Traffic stays pinned with the tag in place, and the next run deploys and points the scheduled job at whatever serves before anything else moves.
1. After a failure or a cancellation before the traffic move succeeded, points `JOB_GRAPH_RELEASE`, `JOB_SEARCH_CATALOGUE`, `JOB_ORIGIN_CATALOGUE_CANDIDATE` and `JOB_DATASETS_MAINTENANCE` at the image the serving revisions run, read again from `status.traffic` (`.github/scripts/deploy_reconcile.sh`), and the datasets worker too when its step ran. The script tries every job, so one it cannot read or update leaves no later job behind, and it fails at the end naming each job it could not return; the worker goes back either way. A job writes only its own image's format root, so without this step a stopped deploy would leave the graph release and search catalogue jobs refreshing roots the serving image does not read, and on a format bump the roots it reads would stop moving. On a rollback it would leave the target's code running beside a store the second check refused. The two migration jobs are left out: a rollback's check runs in the image they hold, so they keep the newest one deployed. A cancellation that landed after Cloud Run received the move finds the new image serving and leaves the jobs on it. A runner lost before this step leaves the jobs on the new image, and the next run's decide step finds them behind and its reconcile step moves them.

Every job the deploy executes moves to the new image before it executes, so none of them runs as the `gcr.io/cloudrun/hello` placeholder a fresh project starts with. The scheduled origin catalogue job, which Cloud Scheduler runs every 15 minutes, stays on the placeholder on a fresh project until a deploy passes the traffic move. The graph release and search catalogue jobs move to the new image before they execute, but a fresh project's first deploy that stops before the traffic move returns them to the image the apis service serves, which is the placeholder, so they too stay on it until a deploy passes the traffic move. A failed job step stops the run before the service moves to the new image.

A run that fails anywhere but a scheduled job's update or a warning step leaves one of three states, and the next run, a rerun included, deploys again from the build in each: a failure before the stage step leaves the previous commit in the template, a failure from the stage step to the release check leaves traffic pinned by name or the `candidate` tag in place, and a failed release check leaves another image serving. That costs a full deploy: about 9 minutes on `dev` and 12 in `production`, most of it the search catalogue run, the two service updates and the build. A failure in settle, the description backfill or the step that makes traffic follow the latest revision again does that before the run ends, and keeps the tag. A run that fails only in a warning step leaves the service released, with no tag, so a rerun deploys nothing. A run that fails in a scheduled job's update leaves the service released and that job on the previous image, so a rerun deploys and moves a scheduled job first, and the reference gate job after its own traffic move. After a failed release check, traffic stays as the check found it, and the next run deploys. A failure before the move leaves traffic pinned to the previous revision, so an `infra` change to the apis service serves only after the next deploy succeeds.

A deploy that adds a protection (a `HONOURS` line, see [Compatibility check](#compatibility-check)) and fails after its migrations, before traffic moves, leaves the migration jobs on its image. A fixed commit that keeps the protection deploys as usual. A revert of the protection is refused with `does not state the protection`, and a push cannot carry the override, so dispatch the caller with **rollback** cleared and `target_sha` and **override_compatibility** both set to the revert's full commit. That is safe when the commit the refusal names never served in this environment, so the revert withholds as much as the image that serves now, and when that refusal is the only `refused` or `unchecked` line of the run. When the serving commit states the protection or could not be read, no override passes the refusal. A revert that also removes a migration file the failed deploy applied is refused with `migration_absent`, which no override passes: keep the file in the revert.

On `dev` a `slow`, `forbidden` or `unavailable` probe still moves traffic, while `production` and `v2` require a `warm` result.

### Compatibility check

One check decides every deploy and every rollback: `verify-compatible` in the newer image, for both stores, against the other image's migration manifest. On a deploy the newer image is the one the run built and the other is the one the apis service serves; on a rollback the newer image is the newest one deployed to the environment, which both migration jobs hold, and the other is the target. After a rollback the serving image is an older one, whose check does not know the protections added since, so it takes no part. `.github/scripts/deploy_compatibility.sh` points `JOB_DATASETS_MIGRATE` and `JOB_PRESENTATION_MIGRATE` at the incoming image on a deploy, leaves them as they are on a rollback, and runs `python -m <migrate module> verify-compatible --other-manifest-env DFO_OTHER_MANIFEST --direction <forward|rollback>` as an execution of each, with the run's direction, logged in as the migrator. The check reads one read-only snapshot and writes nothing. The first check of a rollback is unchecked unless the image a job holds was built from the serving commit or a later one, and still asks the stores. When a deploy's check stops it, the script points each job back at the image it ran before; a deploy that proceeds runs `migrate up` on the jobs in the new image next. Each migration step of a deploy points its job at the new image with its `up` args first, so a check that stopped before it moved either job, and that the override carried past, still leaves `up` running in the new image. On a deploy, a migration job the script cannot read or point at the new image fails the run with exit 1, which the override does not cover. When the script cannot point a job back, it exits 1 naming the job and the image it ran, and the job stays on the incoming image. A cancellation can leave it there too. A rollback is then checked against migrations the store may not have, which can refuse it (`migration_unapproved`) and approves nothing more. The next deploy moves the job, or an operator runs `gcloud run jobs update <job> --image=<the image it ran> --region=<region> --project=<project>`.

The direction comes from the two commits. A target that is an ancestor of the serving image's build commit is a rollback, and a serving commit that is an ancestor of the target is a deploy. A run whose **rollback** input disagrees fails before the check with a line naming the direction, and the override does not change that. Commits that have diverged, or a serving image whose build commit is unknown, leave the check unchecked. The first check reads the serving image's build commit from its config in the registry and prints the registry's error when the read fails. It reads the build commit of each migration job's image the same way. The later rollback checks take the serving image and the commit the first check read, so they make no registry read on a login that may have expired, and they still stop unless that image serves.

The other image's manifest comes from its commit through git alone (`.github/scripts/migration_manifests.py`), so no code of the other image runs. On a deploy that commit is the serving image's `DFO_BUILD_COMMIT`, read from the image's config in the registry; on a rollback it is `target_sha`. Each store's directory is the `migrations` directory beside the `migrate.py` that names its bookkeeping table at that commit, so the builder also finds the manifest of a commit with an older layout such as `src/dataset_store/`, which a deploy over a pre-v2 serving image reads. A dispatched rollback to a commit without `packages/dfo-data-tools/src/dfo_data_tools` is refused before any check (`rollback_target_layout`).

The manifest also lists the protections the commit states. A module that starts to honour rows an earlier migration created, such as the one that hides withdrawn cards in shares, has a line `HONOURS = "<protection>"`, and the builder reads those lines at the commit. An image that states nothing honours none of them, and the check refuses it once the store has a row that needs the protection. A commit that has the code but predates its `HONOURS` line is refused too.

A deploy whose target lacks a protection that the serving commit or a migration job's image states is refused, as a pushed revert of that code would be. The script compares the commits through git, since the incoming image's own check no longer knows the protection. It does not read whether the store has rows that need it. **override_compatibility** passes the refusal only when the step read the serving commit and that commit lacks the protection too: the job's image never served, or it served before a rollback. When the serving commit states the protection, or could not be read, no override passes it. The same holds when the service runs the placeholder image, since migration jobs whose image states a protection mean a service made again over stores in use. Deploy a commit that keeps the protection. If the target must be one without it, dispatch that commit with **rollback** selected and **override_compatibility** set to `<commit> unread`: the migration jobs' own image then asks the stores, and the run stops if they hold rows the target would show.

The execution's exit status decides: 0 approves, 10 and 11 refuse for a code that may be overridden, 20 to 99 refuse for a code that no override passes, and any other status, 4 included, means the check could not run. All but 0 stop the run, and a status from 20 on stops it whatever **override_compatibility** says. Each status from 10 on stands for one code (`OVERRIDABLE` and `NEVER_OVERRIDE` in `src/dfo_apis/stores/database/migrate.py`), which the step prints. When several codes stand, the status names one of them and the log lists them all. An image built before these statuses exits 3 for every refusal. The step cannot tell its codes apart, so it treats the store as unchecked. The step reads the exit status from the execution's task, a second time when the first read gives nothing, names the class and the execution, and prints a `gcloud logging read` query that shows the execution's JSON lines: one `{"refused": <code>, "store", "subject", "count"}` line per reason, or one `{"unchecked": <code>, "store", "error"}` line. A forward deploy can also print `{"warning": <code>, "store", "subject", "count"}` lines, which never refuse: the check exits 0 beside them. The step's own failures, before or around the execution, are unchecked and carry no code. Each line's code decides the next action:

| Code | Class | What it means | Next action |
| :--- | :---- | :------------ | :---------- |
| `v2_jobs_present`, `v2_versions_present`, `v2_definitions_present`, `account_pin_principals`, `dataset_blocks_present` (Datasets); `answer_shares_present`, `v2_components_present`, `component_writes_present`, `component_subjects_present`, `component_withdrawals_present` (Presentation) | refused | The store holds v2 state that the other image, which lacks the migration the line's `subject` names, misreads or rewrites. | Never override. Keep the serving image with the v2 settings off, or pick a target that carries the `subject` migration. |
| `share_withdrawals_present`, `share_revocations_present`, `component_card_withdrawals_present`, `component_card_revocations_present`, `share_input_withdrawals_present`, `share_input_revocations_present`, `computed_address_withdrawals_present`, `computed_address_revocations_present` (Datasets); `operator_withdrawals_present` (Presentation) | refused | A version was taken down (`datasets.withdrawal`, `datasets.version_revocation`), or an operator withdrew any component (`presentation.component_withdrawal`), and the other image does not state the line's `subject`, which the line's `reason` says. The `subject` is `withdrawn_versions_in_components` for the two `component_card` codes, `withdrawn_components_and_inputs_in_shares` for the two `share_input` codes and `operator_withdrawals_present`, `withdrawn_inputs_at_computed_addresses` for the two `computed_address` codes, and `withdrawn_versions_in_shares` for the others. The check knows no more than that about the image. It does not read which shares, cards or analyses show the data. | Never override. Keep the serving image and pause component writes, or pick a target that states the protection. |
| `dataset_blocks_in_api_present` (Datasets) | refused | A dataset is blocked (`datasets.dataset_block`), and the other image does not state `dataset_blocks_in_api`, the line's `subject`: a request to `/api` can build and publish the withdrawn figures again under another version. | Never override. Keep the serving image, or pick a target that states the protection. |
| `api_row_withdrawals_present` (Datasets) | refused | A version was taken down (`datasets.withdrawal`), and the other image does not state `withdrawn_rows_in_api`, the line's `subject`: once the block on the dataset is lifted, or where `--source-corrected` left none, a request to `/api` can build the same rows and serve them. | Never override. Keep the serving image, or pick a target that states the protection. |
| `withheld_contents_present` (Datasets) | refused | A dataset is blocked, or its latest version on `/v2` or `/api` is withdrawn, and the other image does not state `withdrawn_contents`, the line's `subject`: it compares ids alone, so it shows and builds the withdrawn figures under another id of the same content. `datasets` on the line names the first 20 of `count`, each with `withheld_by` (`block` or `withdrawn_latest_version`) and `next`, what ends it. | Never override. Keep the serving image, or pick a target that states the protection. |
| `slot_withdrawals_present` (Presentation) | refused | An operator or owner withdrew a component a v1 card or slot maps to (`presentation.component_withdrawal`), and the other image does not state `withdrawn_versions_in_shares`. | Keep the serving image and pause component writes, or pick a target that states the protection. The override passes it only for a target that has the protection and predates its `HONOURS` line, which the step tests ([Roll back](#roll-back)). |
| none (`does not state the protection`) | refused | A deploy's target lacks a protection the code already deployed states. | Deploy a commit that has the protection. The override passes it only when the line says that the serving commit does not state it. |
| `migration_unrecorded` | refused | The other image holds a migration the store never recorded and the newer image lacks, so the two commits come from different histories. | Never override. Pick a target on the serving image's history. |
| `migration_digest_differs` | refused | The other image's file differs from the one the store or the newer image holds under the same name, or the store's row predates digests. | Pick another target. Override only once `git diff <target> <serving> -- <the file>` shows the two files apply the same statements. |
| `migration_absent` | refused | On a forward deploy, the store records a migration the incoming image does not hold, so its `migrate up` would refuse the store. A deploy that migrated and then a commit that removed the file leaves this. | Never override. Deploy a commit that holds the file at the recorded digest. |
| `history_ambiguous` | refused | The store applied a migration the other image lacks before one they share, so the other image's history does not match the store's. | Never override. Pick another target. |
| `migration_unapproved` | refused | The newer image holds a migration that has no rollback approval at its digest (`_ROLLBACK_SAFE` in `src/dfo_apis/stores/database/migrate.py`). | Never override. On a rollback, pick a target that carries the migration. When a failed deploy left the migration jobs on an image that never served, point them back with the command in [Compatibility check](#compatibility-check) and dispatch again. On a deploy, the migration needs an approval before the serving image can run beside it. |
| `precondition_rows` | refused | An approved migration's precondition still matches rows, `count` of them. | Never override. Let the work that clears those rows end, then dispatch again. |
| `manifest_invalid` | unchecked | The other image's manifest in `DFO_OTHER_MANIFEST` is empty or not a manifest. | Dispatch again. If it repeats, the `error` names what in the manifest is wrong. |
| `store_unreadable` | unchecked | The check could not connect to the store or read it. | Read the `error`, fix the connection or the migrator's access, and dispatch again. |
| `config_invalid` | unchecked | The job ran a migrate module against a table that is no store's bookkeeping table. | Fix the migration job's image or args, and dispatch again. |
| none | unchecked | The step could not run the check: split traffic, a serving or migration job's image without a build commit, a migration job's image older than the serving one, diverged commits, a commit the clone lacks, an image without `verify-compatible`, or a manifest longer than Cloud Run's 32,768-byte limit for one environment variable value, which the step refuses before the execution starts. | Fix the cause the error line names and dispatch again. The commit alone overrides one case, a deploy over a fresh project's placeholder image. |
| none (`outcome=serving_changed`) | unchecked | A later rollback check found another image serving than the first, so another deploy ran during the rollback. | Check that pushes to the branch are frozen, then dispatch the rollback again. |
| none, exit 1 | direction | The **rollback** input disagrees with the commits; the line names the direction. | Dispatch again with **rollback** flipped. The override does not change this. |
| `rollback_target_layout`, exit 1 | layout | The rollback target's tree has no `packages/dfo-data-tools/src/dfo_data_tools`, so the run cannot run its catalogue and graph release jobs. The run stops before it logs in. | Roll back by hand ([Roll back a target without dfo_data_tools](#roll-back-a-target-without-dfo_data_tools)). The override does not change this. |

On a forward deploy, the state codes and `precondition_rows`, `history_ambiguous` and `migration_unapproved` for a file the store has already applied and the incoming image holds print as `warning` lines and do not stop the deploy, because the serving image already runs beside those rows and the incoming image replaces it. A forward deploy still refuses on `migration_unrecorded`, `migration_digest_differs`, `migration_unapproved` for a file about to apply, and `migration_absent`. A forward check that approves prints the `gcloud logging read` query for its execution, since its `warning` lines reach only that execution's log.

**override_compatibility** takes one of two values. Any other value fails the run before the check.

- `<commit>`, the full commit the run deploys, turns each refusal that may be overridden into a warning. Use it for a refusal the operator has verified false.
- `<commit> unread`, the same commit, one space and the word `unread`, also passes every store and state the check could not read. A code no override passes may stand there, and withdrawn data may be shown again. On a deploy whose serving image or migration job's image could not be read, the protections that image states were not compared with the target's, so the deploy may drop one and show everyone what it withholds. Compare them by hand first: `python3 .github/scripts/migration_manifests.py --honours COMMIT` prints the protections of a commit. Run the job again first with the same input, since one failed read of the registry or a store can stop a run. Use `unread` only when an outage leaves no other way back, after a second run and an attempt to fix the cause.

Neither value passes a code the table marks **Never override**, a dropped protection that the serving commit states, or that a migration job's image states when no serving commit was read, or `slot_withdrawals_present` for a target that shows withdrawn cards. The step reads every image and asks every store it can before it decides, so what it could not read hides none of these. A forward deploy that drops such a protection stops before it asks the stores or moves a migration job. It prints the reason and exits 5, with or without the input. The word covers all three checks of a rollback and every rerun of the run, so dispatch again without it once the cause is mended. Read every `refused` and `unchecked` line before either value, since it passes them all at once. After an exit 3, the log of the execution names the codes: use `unread` only when each of them may be overridden. The scripts of a branch tip from before the statuses count every status from 10 on as unchecked, stop, and let the commit alone pass it.

### Roll back

Dispatch the environment's caller (**Deploy dev**, **Deploy v2** or **Deploy prod**) from its branch tip with **rollback** selected and `target_sha` the commit to roll back to, an ancestor of the tip:

```bash
gh workflow run deploy-v2.yml --repo DevelopmentFinanceObservatory/apis --ref v2 \
  -f rollback=true -f target_sha=<commit>
```

Once a version has been taken down, or an operator or owner has withdrawn a component that a v1 card or slot maps to, the compatibility check refuses a target that does not state it hides withdrawn cards. For shares the code is `share_withdrawals_present`, `share_revocations_present` or `slot_withdrawals_present`, and for the v1 card routes `component_card_withdrawals_present` or `component_card_revocations_present`. `slot_withdrawals_present` protects the v1 card routes too: it counts the withdrawal of a component that a v1 card maps to, and every image that states `withdrawn_versions_in_shares` refuses that card on its own routes. `operator_withdrawals_present`, `share_input_withdrawals_present` and `share_input_revocations_present` cover what an image can still show with both of those protections: a stored card whose component an operator withdrew, a card on an analysis computed from a withdrawn version, and the title of a withdrawn card at its `/v2` addresses. `computed_address_withdrawals_present` and `computed_address_revocations_present` cover the analyses themselves, which an image with the other three protections can serve at their own addresses. Stay on the serving image and pause component writes there (`DFO_V2_COMPONENT_WRITES` set to `false`).

No override passes any of these codes but `slot_withdrawals_present`. A target that gives `operator_withdrawals_present` or a `share_input` code can make the stored numbers or the title of a withdrawn card public again. The check of the v1 card routes and its `HONOURS` line came in one commit, so a target that does not state `withdrawn_versions_in_components` does not have the check and would serve the withdrawn numbers again. A target that does not state `withdrawn_inputs_at_computed_addresses` was built before the check of those addresses and would serve the analyses again. A takedown always gives these codes for a target from before each check, so after a takedown no override lets such a target through.

`slot_withdrawals_present` says one thing: the target does not state the protection of shares. The override passes it in one case, a target that has the protection and predates its `HONOURS` line. The step tests that itself, and this command prints `protected` for such a target:

```sh
git merge-base --is-ancestor 9a682acbe "$TARGET" &&
  ! git merge-base --is-ancestor 699197f2b "$TARGET" && echo protected
```

`9a682acbe` is the first commit on `v2` with the whole protection of shares, and `699197f2b` adds the line. A target that holds the line's commit and does not state the protection has reverted it. Earlier commits than `9a682acbe` hold a part of the protection: from `bd36755a4` they hide an operator's withdrawal in a slot, and some hide a withdrawn version in some reads. When the step stops on `slot_withdrawals_present` and the command prints `protected`, read every `refused` and `unchecked` line of both stores, then dispatch again with `override_compatibility` set to the target's full commit. In every other case stay on the serving image and pause component writes. A target without the protection makes the withdrawn numbers public again.

The run takes its workflow and scripts from the tip and builds the target. The newest image deployed to the environment, which the migration jobs hold, runs the compatibility check against the target before the build, again right before the target's apis revision is staged, and a third time after the warm probe, before the worker, the maintenance job and traffic move. The run applies no migration and runs no migration job of the target, so the store keeps the newer schema, and the target's app, worker and maintenance tasks run on it. A run that fails or is cancelled before traffic moves returns every job it moved, and a moved worker, to the serving image.

Before a rollback of the apis service, dispatched or by hand, to an image without `GET /internal/refresh`, remove the liveness probe that calls it, as [deploy/graph-release.md](graph-release.md) describes. The probe otherwise gets a 404 and Cloud Run keeps restarting the target's instances.

A rollback points the scheduled origin catalogue job at the target's image after traffic moves, and the workflow pauses no schedule. The job's build identity covers its own code (`JOB_MODULES` in `packages/dfo-data-tools/src/dfo_data_tools/indexes/origin_catalogue/build/job_identity.py`), so on the target's image it computes another identity and builds on its next tick, reading the graph the service reads. A build that image refuses is built and refused again on every tick. So pause the trigger before every apis rollback, dispatched or by hand, and check that `describe` prints `PAUSED`:

```sh
gcloud scheduler jobs pause "$JOB_ORIGIN_CATALOGUE-tick" --location="$REGION" --project="$PROJECT_ID"
gcloud scheduler jobs describe "$JOB_ORIGIN_CATALOGUE-tick" --location="$REGION" --project="$PROJECT_ID" --format='value(state)'
```

Once the rollback has moved traffic, wait until the two execution listings in [Cited frames](#cited-frames) print nothing, then run the proof block there. It runs the job once on the image the service serves and looks for the format root whose `current.json` holds the identity the run logs, the target's own root included. When it prints `published:`, the run logged `origin_catalogue_job_noop`, `origin_catalogue_job_published` or `origin_catalogue_job_un_retry_failed` with its identity published, and the trigger can resume. When it prints `stop` because the run logged `origin_catalogue_job_refused` or failed, leave the trigger paused and roll forward: the build in the target's format root that the rollback's candidate step verified keeps serving. On any other `stop`, settle it as that section says and run the block again. A rollback that fails or is refused before traffic moves leaves the scheduled job on the serving image, since the job moves only after the traffic move, so resume the trigger at once. Otherwise resume it after the proof, or after the roll forward's deploy. Check that `describe` prints `ENABLED`:

```sh
gcloud scheduler jobs resume "$JOB_ORIGIN_CATALOGUE-tick" --location="$REGION" --project="$PROJECT_ID"
gcloud scheduler jobs describe "$JOB_ORIGIN_CATALOGUE-tick" --location="$REGION" --project="$PROJECT_ID" --format='value(state)'
```

Before the second check, nothing moves onto the target that can write to either store or that a caller or a schedule can reach. Three jobs are the exception, since the stage needs the files they build in the target's format:

- `JOB_ORIGIN_CATALOGUE_CANDIDATE` has no schedule and builds the origin catalogue into a bucket. Its job definition in `infra` (`origin_catalogue.tf`) carries no secret, and its identity holds no Postgres credential.
- `JOB_GRAPH_RELEASE` builds the graph release into a bucket, also on its 2-minute schedule. Its definition (`graph_release.tf`) carries no secret, and its identity holds no Postgres credential.
- `JOB_SEARCH_CATALOGUE` builds the search catalogue into a bucket. Its definition (`search_catalogue.tf`) mounts one secret, the Gemini API key, and no Postgres credential.

Each writes only the target's format root, which the serving image does not read. The staged revision moves after the second check, since its startup queues the datasets move facts sweep and so writes a `datasets.operation` row and a Cloud Task. The warm requests (`/v2` or `/api/skills`, `/api/graph/schema`, `/api/graph/schema/terms/un_system` and `POST /api/search/stated-scope`) write nothing: their handlers answer from in-process caches. The worker and `JOB_DATASETS_MAINTENANCE` move after the second check in every environment.

A rerun of a rollback whose traffic already moved finds the target serving. The check then treats the move as done and the rerun carries on with the steps after it. A first dispatch whose target already serves looks the same, and it redeploys the serving commit, which changes nothing the check guards. A rollback dispatch on v2 waits for no CI on the tip and fails when the `v2` tip moves before the deploy starts, so freeze pushes first.

Once a store holds v2 state, the check refuses every target without the v2 migrations, and nothing removes that state, so a rollback to a pre-v2 image is over for good. Each of these events ends it:

- The first v2 build or job. Its job stays a `datasets.operation` row with a `kind` after it finishes, which `v2_jobs_present` counts in any state.
- The first v2 version, a `datasets.v2_version` row, which `v2_versions_present` counts.
- The first definition registered with identity version 2, which `v2_definitions_present` counts. `admin load-id-map` and `admin prove-ops` register them with `DFO_V2_IDENTITY` off too, and `admin prove-ops --dry-run` registers none.
- The first `account:` pin, which `account_pin_principals` counts.
- The first live v2 answer share, which `answer_shares_present` counts.
- The first v2 component, which the components mount writes and `v2_components_present` counts. Component writes, subjects and withdrawals follow it.
- The first takedown of a version, which the `share_`, `component_card_`, `share_input_` and `computed_address_` codes and `api_row_withdrawals_present` count.
- The first dataset a takedown blocks, a `datasets.dataset_block` row, which `dataset_blocks_present`, `dataset_blocks_in_api_present` or `withheld_contents_present` counts while it stands.
- The first component an operator withdraws, which `operator_withdrawals_present` counts.

The third check runs after the warm probe and before the worker, the maintenance job and traffic move, and a refusal there returns everything the run moved. What remains are the seconds of the worker, maintenance and traffic updates after it, in which a v2 write lands beside a pre-v2 target. Turning the v2 settings off before a rollback to a pre-v2 image closes that window, since no route then writes v2 state.

A fresh project whose apis service still runs the `gcr.io/cloudrun/hello` placeholder has no build commit, so its first deploy is unchecked and stops. Dispatch it with **override_compatibility** set to the commit it deploys. The step knows the placeholder by its name, so this first deploy does not need the word `unread`.

Before a rollback below v2:

1. Check dfo-ai's v2 settings history in the environment. A conversation held while its v2 switch was on may cite a v2 component or a Graph route the target does not serve.
1. Freeze pushes to the environment's branch (`dev`, `main` or `v2`) with a ruleset that blocks updates to it, so no push deploys over the rollback while it runs. The call prints the ruleset's `id`; keep it:

   ```sh
   BRANCH=main
   gh api -X POST repos/DevelopmentFinanceObservatory/apis/rulesets --jq .id --input - <<EOF
   {"name": "freeze-$BRANCH", "target": "branch", "enforcement": "active",
    "conditions": {"ref_name": {"include": ["refs/heads/$BRANCH"], "exclude": []}},
    "rules": [{"type": "update"}]}
   EOF
   ```

1. Turn the v2 switches off on `SERVICE_APIS`, `SERVICE_WORKER` and `JOB_DATASETS_MAINTENANCE`, so no route writes a version or a job. The switches are every `DFO_V2_` variable: `DFO_V2_MOUNT_SERVICE`, `DFO_V2_MOUNT_DATASETS`, `DFO_V2_MOUNT_JOBS`, `DFO_V2_MOUNT_SEARCH`, `DFO_V2_MOUNT_GRAPH`, `DFO_V2_MOUNT_COMPONENTS`, `DFO_V2_COMPONENT_WRITES`, `DFO_V2_KEEPING`, `DFO_V2_IDENTITY`, `DFO_V2_DEFINITION_ROWS`, `DFO_V2_ANSWER_SHARES`, `DFO_V2_ANSWER_MEMO` and `DFO_V2_LIVE_SLOT_PASS`. `infra` sets every one of them from `v2_settings` in the apis stack's `env.auto.tfvars`, so set them to `"false"` there and apply, since an apply puts back a value removed by hand. List what each resource sets, then remove by name any switch that still reads on. A switch with a literal value goes with `--remove-env-vars`; one whose value comes from a secret prints as `(from a secret)` and goes with `--remove-secrets`:

   ```sh
   for SERVICE in "$SERVICE_APIS" "$SERVICE_WORKER"; do
     gcloud run services describe "$SERVICE" --region="$REGION" --project="$PROJECT_ID" --format=json |
       jq -r --arg s "$SERVICE" '.spec.template.spec.containers[].env[]? | select(.name | ascii_upcase | startswith("DFO_V2_")) | "\($s) \(.name)=\(.value // "(from a secret)")"'
   done
   gcloud run jobs describe "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" --format=json |
     jq -r '.spec.template.spec.template.spec.containers[].env[]? | select(.name | ascii_upcase | startswith("DFO_V2_")) | "\(.name)=\(.value // "(from a secret)")"'
   gcloud run services update "$SERVICE_APIS" --remove-env-vars=<NAME>,<NAME> --region="$REGION" --project="$PROJECT_ID"
   gcloud run services update "$SERVICE_APIS" --remove-secrets=<NAME>,<NAME> --region="$REGION" --project="$PROJECT_ID"
   ```

   Run the same two commands for `SERVICE_WORKER`, and `gcloud run jobs update "$JOB_DATASETS_MAINTENANCE"` with the same flags for the maintenance job.

1. Let every queued or running v2 job end. Connected to the datasets store as [deploy/postgres.md](postgres.md) describes, this lists them, and the rollback waits until it returns no row:

   ```sql
   SELECT id, kind, state, updated_at FROM datasets.operation
   WHERE kind IS NOT NULL AND state IN ('pending', 'running') ORDER BY created_at;
   ```

1. Dispatch the rollback. Each refusal names its code; the table in [Compatibility check](#compatibility-check) gives the next action for each. No v2 state code is ever overridden: keep the current image with the v2 switches off instead.
1. Once the run ends, disable the caller and cancel every run of it that has not completed (see [Keeping a manual rollback](#keeping-a-manual-rollback)), then lift the ruleset with `gh api -X DELETE repos/DevelopmentFinanceObservatory/apis/rulesets/<id>`.

To roll forward, enable the caller and dispatch it with `target_sha` the branch tip and **rollback** cleared.

A dispatched rollback needs a target built from the current layout, with the `dfo_data_tools` package under `packages/dfo-data-tools/src/`. Production runs the current layout before `/v2` is turned on there, since dev releases to main first.

#### Roll back a target without dfo_data_tools

A target older than the `dfo_data_tools` package keeps its catalogue and graph release modules at the top level (`origin_catalogue`, `graph_release`), and the dispatch refuses it with `rollback_target_layout`. Roll back to such a commit by hand, from an image a deploy of it pushed: freeze pushes to the branch and disable the caller as [Keeping a manual rollback](#keeping-a-manual-rollback) describes, then move the worker, the apis service and the three scheduled jobs with the commands in [Rollback floor for account callers](#rollback-floor-for-account-callers), with `OLDER_SHA` the target. Run the check in that section first and stop where it says. Such a target predates v2, so it cannot run beside a store that any of the events above has reached, the takedown of a version included.

Run these operator commands on the image that serves, and never during the migrate step: `admin migrate-pins`, `admin takedown` (which refuses on another one, [by its `--serving`](takedown.md)), `admin load-id-map`, `admin prove-ops` and `admin write-names`.

Before the image that registers write grants (migration `1017`) takes traffic, let every queued or running v2 job end. A writer older than the grants registers no object names, so a takedown finds its objects only by listing, and `recover` reports them on a `datasets_withdrawn_objects_found` line.

The compatibility check lets a rollback reach an image that records no named Parquet, the `data` entry of a version's `files`. That image serves the stored versions and loses none, with five differences. It has no `format=frame`, which answers `400 request_invalid`. `ai` and the SDK read `files.parquet` there, since its facts list no `files.frame`. A build there can drop `data` from a version `admin write-names` repaired, when the build gives the same rows as a version kept from a pinned frame that no build has completed. Route 8 and route 10 list `data` among a version's `files`, and the link it gives, `/data?format=data`, answers `400 request_invalid`. `format=parquet` answers the canonical frame, whose cells are ids. Every version that image builds has no `data`. To see whether a version is affected, read `files` in the answer of `GET /v2/datasets/{id}/versions/{cv}`: an entry named `data` is the broken link. Stop a running `admin write-names` before the rollback, and keep the website on v1 versions while that image serves. After rolling forward, run `admin write-names` again ([Files with the names](#files-with-the-names)), since the JSON rows of a version built in between, or of a repaired one that lost its `data`, answer `503` until it has.

A charged `hold` row (migration `1013`) that a rollback ends leaves its units spent. The account's allowance for that UTC day is lost, and nothing refunds it after the roll forward.

An image without migration `1029_v2_dataset_block.sql` knows no dataset block: a blocked dataset builds and publishes again under it, and the versions it published stay when the later image refuses new ones. The check refuses a rollback to one as `dataset_blocks_present` while any block stands. A lifted block does not refuse the rollback, and such an image imports old frames of its dataset unchecked, so run neither `admin migrate-pins` nor `admin backfill-cited-frames` on it. An image with the migration that does not state `HONOURS = "dataset_blocks_in_api"` builds a blocked dataset through `/api`, and the check refuses it as `dataset_blocks_in_api_present` while any block stands. An image that does not state `HONOURS = "withdrawn_contents"` compares ids alone, on `/api`, on `/v2` and in Search, and the check refuses it as `withheld_contents_present` until every block is lifted and every dataset taken down has a new latest version. It then passes the check, and still compares by id alone, so run neither `admin migrate-pins` nor `admin backfill-cited-frames` on it: they can import an old table with the withdrawn figures under another id. A takedown run on it leaves the same figures public under their other ids. After the roll forward, repeat every takedown made on it, which stores what its blocks lack. An image without migration `1032_v2_takedown_cause.sql` has no `--again`: its `admin takedown` of a version that a build issued again closes the version and leaves the lifted block of its dataset lifted. The same holds for a version that a lift freed and no build issued again: it stays free, so the first build after the roll forward can publish it. Its builds issue no freed version again, and its takedowns name no version that is freed or public again, so `purged` with exit 0 does not say there that every one is closed. After the roll forward, repeat with `--again` every takedown made during the rollback, whether its version was issued again or only freed.

A rollback that turns `DFO_TAKEDOWN_COMPONENTS` off leaves every takedown run during it unfinished: the version is withdrawn, its components are not, and copies cached at the edge are not purged. `admin takedown` exits 4 at best, even when no component is left, and `admin withdraw` exits 1 and does nothing. The last line of each says what was not done and gives the command to repeat after components are on. Keep each command. After the roll forward, repeat them and require exit 0, as the [takedown guide](takedown.md#repeat-this-command-after-components-are-on) describes. `recover` names the takedowns that still have components left. It does not name a refused `admin withdraw`.

### Keeping a manual rollback

Every push deploys its commit while the environment's caller workflow is enabled, whatever traffic a rollback left. The caller is `deploy-prod.yml` for `production`, `deploy-dev.yml` for `dev` and `deploy-v2.yml` for `v2`. A rollback is a dispatch of that caller, and GitHub refuses to dispatch a disabled workflow, so the caller stays enabled while the rollback runs, with pushes to the branch frozen by a ruleset. Disabling a workflow stops new runs from being triggered, but it does not cancel a run that has not completed (`pending` in the concurrency queue, `waiting` for approval, `queued` or `in_progress`), and such a run replaces the rollback when it moves traffic. Once the rollback run ends, disable the caller, then cancel every run the listing prints, then lift the ruleset. For `production`:

```sh
gh workflow disable deploy-prod.yml -R DevelopmentFinanceObservatory/apis
gh run list -R DevelopmentFinanceObservatory/apis --workflow deploy-prod.yml --json databaseId,status -q '.[] | select(.status != "completed")'
gh run cancel <databaseId> -R DevelopmentFinanceObservatory/apis
```

A merge while the caller is disabled starts no run, and enabling the caller starts none either. When a fix is merged, enable the caller and dispatch it, which deploys the branch tip:

```sh
gh workflow enable deploy-prod.yml -R DevelopmentFinanceObservatory/apis
gh workflow run deploy-prod.yml -R DevelopmentFinanceObservatory/apis --ref main
```

For `dev`, use `deploy-dev.yml` in the same commands, and `--ref dev` in the dispatch; for `v2`, `deploy-v2.yml` and `--ref v2`.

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
The reference gate is `datasets-maintenance reference-gate`, the one command of its own job, `$JOB_DATASETS_REFERENCE_GATE` below (`<namespace>-datasets-reference-gate`, dfo-infra's apis output `datasets_reference_gate_job_name`). The apis deploy points the job at the serving revision's image right after traffic moves, when the environment sets `JOB_DATASETS_REFERENCE_GATE`. It runs the listing to the execution's logs with the exceptions the job's definition names: `SPEC_ID@CONTENT_VERSION=DISPOSITION` entries, the `--accept` form of the listing. The list goes in an object in the pinned bucket, such as `gs://$PINNED_BUCKET/reference-gate/accepts-<stamp>.txt`, in UTF-8, one entry or more per line separated by U+0020 spaces or tabs, lines ending in `\n` or `\r\n`, with a line starting `#` read as a comment. Anywhere in the text, comment lines included, the gate refuses a `\r` outside `\r\n`, a control character other than tab and newline, a format character such as the byte order mark or U+202E, a line or paragraph separator, and a space other than U+0020, such as U+00A0. `REFERENCE_GATE_ACCEPTS_URI` on the job names that object with its generation, `gs://$PINNED_BUCKET/reference-gate/accepts-<stamp>.txt#<generation>`, so the gate reads those bytes alone and a rewritten object fails it until dfo-infra names the new generation. The pinned bucket has no lifecycle rule, and the job's identity reads it. A short list may instead go in `REFERENCE_GATE_ACCEPTS`, in the same form, since Cloud Run caps one variable's value at 32 KiB, and dev's 975 entries take 86 KB. The gate accepts what either names, and its `datasets_reference_gate_accepts` line counts the entries each source holds and names the object's `generation` and `sha256`. It then judges every recipe row not at version 2 and fails on each `settleable` one the exceptions do not name as `recipe_unmigrated`, one `datasets_reference_gate_unswept` line per row, whether or not a card draws it, since a derived root nested in another recipe is read through that recipe alone. It exits 0 when both pass, 1 otherwise, and 2 when it cannot finish: a malformed exception, an entry whose spec id or content version is no stored id (a flag form, an inline comment or entries joined by a comma) or whose ids are of two families (`spec_` with `ocv_`, or `ops_` with `cv_`), a character the text may not hold, named with its line and column, a pair the two sources name in different dispositions, a URI that pins no generation, or an object it cannot read exits 2 with one `datasets_maintenance_failed` line naming the object and the cause, before it judges anything. A pass means no writer stored a version 1 row after the last sweep it saw. The job takes no arguments, and its identity reads both databases and both artifact buckets and writes none of them, so executing it needs `run.jobs.run` alone. The deploy of an `ai` release from before `/v2` executes it before an image that replays version 2 alone takes traffic. The deploy of the `/v2` release does not. The job's environment, `REFERENCE_GATE_ACCEPTS_URI` and `REFERENCE_GATE_ACCEPTS`, is set in dfo-infra's apis stack, per environment, and changes only by an apply there.

1. Once infra#262 and infra#266 have applied in the environment, move the apis services onto the newest release, `$RELEASE_SHA`, with `DATASETS_ANALYSIS_REFUSE_UNMIGRATED_RECIPES` and `DATASETS_RECIPE_WRITE_FENCE` unset. Before the services move, the apis deploy applies the eight datasets migrations this release adds, in order: `0053_frame_recipe_preimage.sql`, which creates `datasets.frame_recipe_preimage`, where the sweep writes each row's pre-image; `0054_reference_gate_reader.sql`; `0055_version_artifact_move_facts.sql`; `0056_analysis_answer_facts_basis.sql`; `0057_version_root_reads.sql`; `0058_version_record_labels_incomplete.sql`; `0059_move_facts.sql`; and `0060_frame_run_warning_reporter_count.sql`. They only add. `0054_reference_gate_reader.sql` grants the role `reference_gate_reader` its reads, and `0059_move_facts.sql` grants it `datasets.move_facts`, so both need infra#262, which creates that role: without it 0054 fails, and 0055 to 0060 do not apply. It also points the maintenance job at the new image, and the reference gate job at it once traffic moves. In an environment whose deploy does not set `JOB_DATASETS_REFERENCE_GATE`, point that job at the same image by hand:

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
   ACCEPTS=""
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
       python -m harness.recipe_backfill --publish-unserved --references references.jsonl
   fi
   ```

   Each line names a reference and its `disposition`; the last line holds the `totals`. The execution's logs carry one `datasets_frame_references_listed` summary line. `gcloud run jobs execute` fails alike when the listing exits 1 or 2, so the block reads the listing's exit from the object: the listing writes the list on exit 0 and 1 and none on exit 2, when the run or its write fails. The block prints that exit, copies the list down and runs the backfill on 0 and 1, and stops on 2, whose cause the execution's logs give. The run refuses to overwrite an object, so each run takes a new timestamp. dfo-ai's backfill counts every line other than `recipe_missing` and leaves it alone.

   Run the listing again, with the backfill after each listing, until it exits 0. A `recipe_missing` line names a recipe the backfill has not published yet. The publish door stores the backfill's recipe at version 2, or stores one it cannot bring there as sent at version 1, so the pair reads `recipe_unmigrated` or `recipe_frozen` on the next listing, as those lines say. A version 2 body outside the canonical form is refused with `request_invalid` naming its faults and stores nothing, so the pair stays `recipe_missing`: settle it with its owner or accept it. A `recipe_unmigrated` line names a row the sweep left at version 1, which fails the gate until it is settled or the owner accepts it. A `recipe_frozen` line names a card or share slot on a recipe the runner never computes again, which keeps the frame it loads. An `artifact_missing` line names a pair no read can draw, for a reason the table gives; settle it with its owner. An `artifact_expired` line names a frame the card load refuses until a refresh restores it. Pass each pair the owner has accepted as `--accept=SPEC_ID@CONTENT_VERSION=DISPOSITION`, the disposition its lines show, one flag per pair, each appended to `ACCEPTS` after a comma. An acceptance covers every card and share slot drawing that pair while the pair takes that disposition, so a pair the owner has not accepted fails the gate, and so does an accepted pair that takes another disposition, as a `recipe_frozen` pair whose frame ages out and turns `artifact_missing`. The summary line lists the accepts that matched a reference in `accepted` and those that matched none in `accepts_unmatched`. An `--accept` naming a disposition alone exits 2. Acceptance is keyed on the pair, not the card, because an owner's edit gives a card a new revision, and a pair in the same state is the same frame whatever card draws it.

   Once the listing exits 0, write the entries the last listing took to `accepts.txt`, one `SPEC_ID@CONTENT_VERSION=DISPOSITION` per line, then copy it to a new object in the pinned bucket and read its generation. The upload creates the object or fails, so the generation it reads is the one this upload wrote:

   ```sh
   ACCEPTS_OBJECT="gs://$PINNED_BUCKET/reference-gate/accepts-$(date -u +%Y%m%dT%H%M%SZ).txt"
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

### Replay keys of recipes that leave members out

`datasets-maintenance rekey-left-out-recipes` runs by hand in each environment, once every apis and worker instance is on an image that hashes what each `leave_out` name covered into a recipe's replay key. A recipe stored by an older image holds the key without that coverage, and the newer image refuses a repeat write of its frame until the row is re-keyed. An older image refuses a re-keyed row the same way, so do not run it while one still serves. The newer image can serve while it runs. Run the dry run first:

```sh
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=rekey-left-out-recipes,--dry-run
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=rekey-left-out-recipes
```

The `datasets_recipes_rekeyed` line counts the rows and names the `run_id`. Keep every `run_id`. The run exits 1 when it leaves a row, each named on a `datasets_recipe_rekey_skipped` line, or refuses to start on a row it cannot read (`datasets_recipes_rekey_refused`). A second run rewrites only rows an older image stored since, so run it again if one wrote after the first run.

To roll back to an older image, run `restore-recipes,--run=$RUN_ID` for each re-key run immediately before the traffic move, since that image computes the former keys. A recipe the newer image stored itself has no pre-image and keeps its key, and the older image refuses to repeat it. After the next roll forward, run the re-key again, since the restore put the former keys back.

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
scheduled origin catalogue, graph release and search catalogue jobs at that commit's image, so the scheduled runs keep its format roots current (see [deploy/origin-catalogue.md](origin-catalogue.md), [deploy/graph-release.md](graph-release.md) and [deploy/search-catalogue.md](search-catalogue.md)). An image older than `4be674b7d` cannot open a graph release; [deploy/graph-release.md](graph-release.md) gives the rollback floor, the environment older images read, and the liveness probe to remove before a rollback to an image without `GET /internal/refresh`.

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

So no dispatched rollback may reach such an image while the website sends `user:` callers or a `user:` pin exists. `verify-compatible` refuses every such image with `migration_unapproved`, since each lacks Datasets migrations 0052 to 0065, which carry no rollback approval.

An `account:<service-account email>` pin, which a caller holding the `pin` grant writes under account-mode admission, breaks an older image the same way. Images older than `1021_v2_live_components.sql`, the pre-v2 image among them, rewrite those pins in `settle`, so `verify-compatible` refuses them with `account_pin_principals` while such a pin exists.

If an older image is needed anyway, run the compatibility check by hand first, from a checkout of the branch tip, with `gcloud` and `docker` logged in to the project and its registry:

```sh
MODE=rollback TARGET="$OLDER_SHA" GITHUB_OUTPUT=/dev/null \
  JOB_DATASETS="$JOB_DATASETS_MIGRATE" JOB_PRESENTATION="$JOB_PRESENTATION_MIGRATE" \
  SERVICE="$SERVICE_APIS" REGION="$REGION" PROJECT_ID="$PROJECT_ID" \
  .github/scripts/deploy_compatibility.sh
```

It refuses, and prints a `gcloud logging read` query for each store. Run both queries. Stop, and keep the serving image, unless `migration_unapproved` is the only code in their lines. Any other code names state the older image mishandles: with `share_withdrawals_present`, `share_revocations_present`, `slot_withdrawals_present`, `operator_withdrawals_present` or a `share_input` code it makes withdrawn numbers public again. Stop too when a store is unchecked. Take no version down while the older image serves.

Then set `API_KEYS_ENABLED=false` on the website and roll it onto a new revision, so it names every caller `ip:` again. Then move the services and the scheduled jobs to the older commit's image by hand, without dispatching it, so its `settle` never runs and both kinds of pin stay intact:

```sh
IMAGE="$REGION-docker.pkg.dev/$PROJECT_ID/$AR_REPO/dfo-apis:$OLDER_SHA"
gcloud run services update "$SERVICE_WORKER" --image="$IMAGE" --region="$REGION" --project="$PROJECT_ID" --quiet
gcloud run services update "$SERVICE_APIS" --image="$IMAGE" --region="$REGION" --project="$PROJECT_ID" --quiet
SERVICE="$SERVICE_APIS" REGION="$REGION" PROJECT_ID="$PROJECT_ID" \
  JOBS="$JOB_ORIGIN_CATALOGUE $JOB_GRAPH_RELEASE $JOB_SEARCH_CATALOGUE $JOB_DATASETS_REFERENCE_GATE" \
  .github/scripts/deploy_reconcile.sh
```

`$JOB_DATASETS_REFERENCE_GATE` is empty where the environment names no reference gate job, and an empty value adds no name to the list.

On a target without the `dfo_data_tools` package, run these two as well:

```sh
gcloud run jobs update "$JOB_ORIGIN_CATALOGUE" --args=-m,origin_catalogue.job --region="$REGION" --project="$PROJECT_ID" --quiet
gcloud run jobs update "$JOB_GRAPH_RELEASE" --args=-m,graph_release.job --region="$REGION" --project="$PROJECT_ID" --quiet
```

They set the origin catalogue and graph release jobs' args to that image's modules, since a deploy of the current layout set them to `dfo_data_tools.indexes.origin_catalogue.build.job` and `dfo_data_tools.release.jobs.job`, which the older image lacks, and every tick of either job would fail and leave the older image's catalogue and release unrefreshed. The reconcile command points the three scheduled jobs at the digest the older revision serves, which Cloud Run records for the service. Setting a job by tag (`dfo-apis:$OLDER_SHA`) would leave an image string that never equals the serving digest, so the next push to the branch would see the job behind, deploy, and undo the rollback. Run the script from a checkout of this repository after the traffic move, so the serving revision is the older one. The recipe moves the worker, then the apis service, then all three scheduled jobs after the traffic move. A dispatch moves the graph release and search catalogue jobs before the services and the origin catalogue job after them; both end with the worker and the scheduled jobs on the apis service's image. The datasets maintenance job and the two migration jobs stay on the newer image: the maintenance job's scheduled tasks run there as they do between a deploy's steps, and leaving it there is what keeps the older `settle` from ever running. The recipe skips the dispatch's candidate job steps and relies on the older format roots still holding their last build (see [deploy/origin-catalogue.md](origin-catalogue.md) and [deploy/graph-release.md](graph-release.md)). Dispatch the current commit again before turning keys back on.

## Datasets v2 operator tasks

Each task below is a `datasets-maintenance` subcommand run as the maintenance Cloud Run job. `src/dfo_apis/maintenance/cli.py` documents every argument, output line and exit status.

Use the operator guides for [version takedown](takedown.md), [component withdrawal](withdraw.md), [memo and file purges](purge.md) and [restoring service or recipes](restore.md).

### Answer memo and the mixer

With `DFO_GRAPH_GENERATION_FOLLOWS_RELEASE=true` and `DFO_V2_ANSWER_MEMO=true`, Search admits and publishes answer-memo entries only while the live mixer serves the bound release's `dc_serving_revision` alone. Search reads the mixer's revision from the Cloud Run Admin API through `DFO_GRAPH_GENERATION_SERVICE`, refreshes it at most once a minute while memo requests arrive, and trusts a read for at most 300 seconds. An unknown read, split traffic or another revision turns the memo off for those requests until a read matches, and the requests still resolve live. A fixed `DFO_GRAPH_GENERATION` token never matches, so set `DFO_GRAPH_GENERATION_SERVICE` before turning both settings on. The conversion catalogue reloads after a release swap commits.

### Takedown

`admin takedown cv_... --reason TEXT --serving COMMIT` has no undo command (a version returns only through [`admin lift-block --reissue` and a build](takedown.md#if-the-takedown-was-a-mistake)), and [names the other versions](takedown.md#6-read-the-versions-that-the-run-lists) that may hold the same data. It blocks the dataset of each version it withdraws until `admin lift-block spec_... --reason TEXT --apply` [lifts the block](takedown.md#correct-the-source-and-lift-the-block), or leaves it open with `--source-corrected`. It runs as the takedown account, which can create, read, list and delete objects in both datasets buckets. It withdraws the version and every version derived from it, tombstones every registered and listed name in both buckets, and writes each version's purge row in the same run, exiting 0 with `state` `purged` when nothing is owed. Exit 3 means a check after the tombstones found a live object, and exit 1 a listing or write that failed, shares or old cards that could not be read (`shares_unread`, `old_cards_unread`), or other versions, what draws on them or the public versions to compare that could not be read (`other_versions_unread`, `other_version_draws_unread`, `overlaps_unread`); a second run retries them. Exit 1 comes before exits 3 and 4, and `state` and `withdrawing` still say whether the takedown finished. A search for other versions that failed on its own or ran out of time is named in `other_versions_incomplete`, and the run exits 4. Exit 4 also means every version is purged while `DFO_TAKEDOWN_COMPONENTS` is off and components or pages not yet withdrawn still draw on the versions it reached, or that count could not be read. The line names the count as `drawn_components`, or the error as `drawn_components_unread`. A job with no `PRESENTATION_STORE_RUNTIME_DB_USER` can read neither the components nor the shares, and exits 1. Exit 4 has three more causes: a version in `standing_versions` is neither taken down nor accepted with `--accept-standing`, a dataset in `uncovered_in_v2` is not accepted with `--accept-uncovered`, or shares are left for a person to settle (`shares_unnamed`). A takedown that finds nothing drawn and none of these exits 0 with component takedown off. The `datasets_version_taken_down` line counts `tombstoned_objects` and `failed_writes`, and lists in `soft_deleted_pinned` the pinned objects a tombstone replaced, whose old generations stay in soft delete until the bucket's hard-delete time, and no operator action removes them sooner. A tombstone does not destroy bytes. Soft delete keeps a replaced generation, and a withdrawn version's bytes can be restored for 90 days; this is accepted.

The run withdraws the version and every version derived from it in one transaction, so a run cut short has withdrawn the whole tree or none of it, and a rerun tombstones what is left. The whole transaction has 25 seconds unless `--time-limit` sets another limit. That covers the wait for the retention lock, which publications, name registrations and pinned map rows hold while they commit, and for every row lock after it; a run that times out writes nothing, writes a `datasets_maintenance_failed` line naming the lock in `waited_on`, exits 1, and is rerun.

### Rebuild after a build fix

A fix to the code that builds versions leaves the versions already stored as they are. A base head is built again within 24 hours or 7 days, when its window passes and a request arrives, but a derived head has no age limit: until one of its inputs moves, it is served as it was stored. A fix that reaches the rows of every dataset raises `BUILD_RULES` in `stores/database/stored_facts.py`, and each head made under a lower number is then built again on its next request or daily run. An edit of `series_prices.toml`, or of the UN declarations or exclusions in `registry.toml`, needs neither: it makes due the heads over the series it changes. For a fix that reaches some heads alone, run `admin mark-stale`. Pass as `--before` the instant the rollout finished, when no instance of the old image takes requests or jobs any more. An earlier instant leaves out what the old image built during the rollout, and an instant in the future is refused.

For example, an image stores the growth of some series with no rows. Once the fixed image serves everywhere, count the heads to mark:

```sh
datasets-maintenance admin mark-stale --before 2026-12-22T10:00:00Z --operation growth
```

The run writes a `datasets_stale_marks_planned` line and changes nothing. `heads` is the count to mark, `selected` those that match the options and `derived` those that follow one of them, directly or through other derived datasets. `blocked` counts the heads left out because a takedown block refuses their builds, and `withdrawn` those left out because their latest version is withdrawn though no block stands. `without_source` counts the heads whose build recorded no source, which `--source` cannot select: a fault that stopped a build from reading its source leaves such heads, so select them by `--variable`, `--shape` or `--empty`. `over_anonymous_rows` counts the heads to mark that hold more than 100,000 rows or follow a dataset that does. `live_shares` and `live_components` count the readers whose dataset becomes stale, and `live_rebuilds` the datasets the daily passes will build for them. A second line, `datasets_empty_heads_counted`, counts every current head stored with no rows, whatever the options: `total`, `growth_operation` for those with a growth step, `growth_rate_base` for base datasets whose variables have the `growthRate` stat type, `growth_rate_unknown` for base datasets whose stat type is not recorded, so that `growth_rate_base` can fall short by up to that many, `unknown` for heads that record no row count, and `withdrawn` for empty heads that are withdrawn, which the other counts leave out. `--operation growth` selects the first kind of growth dataset and `--shape stat_type=growthRate` the second, except a base dataset that names one variable, which `--variable` selects. An empty version can be right, so compare the count with what the fault explains. Without `--apply` the run is safe on a production database: it reads in short read-only transactions that no request waits for, ends any statement that runs past 10 seconds, and prints counts only.

Check the counts, then mark, giving the value of `heads`:

```sh
datasets-maintenance admin mark-stale --before 2026-12-22T10:00:00Z --operation growth --apply 42
```

The run is refused, with exit 1 and no mark, when more heads than that are now to be marked: count again. It marks 500 heads to a transaction, and after an interruption the same command marks the rest. Its `datasets_marked_stale` line gives `marked`, `locked` for the heads another transaction was using, which it passes over, and `blocked_since_plan` for those a takedown blocked after the run counted. When `locked` is above 0, or a statement waits more than a second for a takedown to commit or for a table a migration has locked, the run exits 1 with a `datasets_maintenance_failed` line: run the same command again.

Count again 30 minutes after the rollout finished, with the same options and the same `--before`. A build the old image began can run that long and publish after the first run, and a dataset it stored for the first time had no head to mark. Mark again unless `heads` is 0.

Choose the options by where the fault was. `--operation` selects derived datasets with that step, for a fault in the step itself. `--source`, `--variable` and `--shape FIELD=VALUE` select by what a build read, for a fault in the build of base rows, and the derived datasets that follow a selected base are marked with it, even when the base comes back with equal rows. Different options narrow the selection. `--empty` marks only the heads stored with no rows, alone or with the others: `--operation growth --empty` is the narrowest choice for the example. `--all` selects every head and cannot be combined with them.

A marked dataset is built on the next request to `POST /v2/datasets/{id}/versions` from a caller allowed to build it. Until then that route stops answering some callers with the stored version. An anonymous caller gets `401` for a build over 100,000 rows or 40 source requests, and for one past the synchronous budget that no live job is building. A signed-in caller whose build needs the worker gets `503` while `backlog_max` jobs are live, a cap the daily runs below also fill. Links to stored versions keep working. Choose the narrowest options, and expect these refusals from a large `heads` or `over_anonymous_rows`. The route judges a build by its own estimate, so `over_anonymous_rows` is a guide.

The run never marks a dataset under a [takedown block](takedown.md), nor one derived from it, since the block refuses every build of it. Such a dataset can still serve a clean version while the block stands for an older one, and a mark would turn that answer into a 410. A mark on another dataset it follows does the same, and `blocked_stale` counts the blocked datasets that would stop answering, with any that have already stopped because of their age or an input: when it is above 0, lift those blocks first if the source is corrected, or choose narrower options. A lift marks only the datasets whose latest version is withdrawn, so after each lift count again with the same options and the same `--before`, and mark what the block had kept out.

A withdrawn head without a block had its block lifted, or its source was corrected before the takedown. The run does not mark it, but a mark on a dataset it follows makes it stale too, and `withdrawn_stale` counts those. The next request builds such a dataset, and publishes a new version if the rows differ from the withdrawn ones.

The daily `reconcile-slot-holds` run queues the marked datasets that live shares read while `DFO_V2_LIVE_SLOT_PASS` and `DFO_V2_KEEPING` are on, and it and `refresh-live-components` queue those that live components read while `DFO_V2_COMPONENT_WRITES` is on. A run stops queueing once `backlog_max` jobs are live (`DATASETS_OPERATION_BACKLOG_MAX`, 20 by default), and the next daily run goes on with the oldest, so `live_rebuilds` far above that cap takes several days. Then each of the two tasks queues, in the places left, the check for amounts counted twice of at most 100 calculated versions that a card, a share or a citation keeps (`upkeep.enqueue_pinned_checks`), the longest unchecked first. A `datasets_pinned_checks_left` line counts those a full backlog left to the next run, and is no failure. To go faster, run the two tasks by hand as the queue drains.

A build that gives other rows publishes a new `cv_`, and the old version still opens at its own link until it expires. Withdraw it with `admin takedown` if nobody should read it. A dataset whose input is fixed to a version goes on reading that version, so post it again over the new one.

The mark does not repair a fault in a version's facts or labels alone. The rebuild then finds equal rows, which have the same `cv_`, and an unexpired version's row and files stay as they were. A version that nothing keeps expires 30 days after publication at the latest, and the first build after that rewrites its facts and files. A kept or cited version does not expire, so no command rewrites it. Do not use `admin takedown` for this fault: it breaks the version's links, and a build that finds the same rows cannot publish a withdrawn `cv_` again unless `admin lift-block --reissue` names it.

#### After a rollback past a change to the steps of a calculation

A stored derived definition is read as it was written, and an image older than a member of a step does not know the member. It can then build another calculation under the same `spec_` id and make it the head. An image without `period: "all"` on an `aggregate` step gives one row a year, one without `operation` on a `rank` step ranks by the sum, one without `partition_by` ranks over every group at once, and one without `by` on a `compare` step pairs the columns the two sides name alike, so a flow stands beside the flow of the same direction in place of its reverse. A `rank` with `period: "all"`, `limit: "all"` or a span of years fails there with `internal_error`.

On a deploy, the worker moves to the new image before the apis service takes a post, as the order in [Workflow stages](#workflow-stages) has it. Keep that order in a deploy by hand: with the apis service first, a new definition can reach a worker that reads it wrongly.

After a rollback to an image older than such a member, the heads it builds are wrong until they are built again, and marking them while it serves has it build them the same way. Roll forward first. Once the new image serves everywhere, run `admin mark-stale` for the three operations, with `--before` the instant that rollout finished:

```sh
datasets-maintenance admin mark-stale --before 2026-12-22T10:00:00Z --operation aggregate --operation rank --operation compare
```

Then mark with `--apply` and count again 30 minutes later, as above.

### Identity map

The rehearsal reads one snapshot of every version 1 reference the services store. `admin collect-identity-references --ai-bucket BUCKET --out PATH` writes the part that the Datasets and Presentation databases and `ai`'s frame bucket hold, and reads both databases without writing to either. It stops on a column that `src/dfo_apis/maintenance/identity_snapshot.py` neither reads nor excuses, and names it: declare the column there, then run again. It also stops on a table outside the `datasets` and `presentation` schemas, and on a declared column its role has no grant on, except those of the two migration tables. `CREATED_BY` in `src/dfo_apis/maintenance/identity_parts.py` lists every table with the migration that creates it, so a migration that creates or drops a table needs a change there. A database that serves version 1 alone lacks the tables of the migrations numbered from 1000. The run goes on without a table only when the store's migration table stops before the migration that creates it, so there its role also needs `SELECT` on `datasets.dataset_store_schema_migrations` and `presentation.presentation_store_schema_migrations`, which the runtime roles do not have. Any other missing table stops the run, which names it: one whose migration, or a later one, is recorded, and any at all when the database has a table whose migration is not recorded. When a migration is still to be applied and a later one already is, the message names its file. If it was never applied, apply it, then run again. If its table was there before, restore the table first: applying the file would make an empty one, and the run would pass with references missing. The assembler refuses a part that does not account for every table, so collect again after a table is added. In the bucket it stops on an object outside the prefixes that file declares, and names the prefix. `ai` and the website each write a part of their own database. `src/dfo_apis/maintenance/identity_parts.py` defines the part format and lists the sources each service counts.

Use one apis commit for the release label, the apis collector, the assembler and the rehearsal: the commit of the image that will run `admin load-id-map`, which refuses a rehearsal made under another cutover taxonomy. That is the image `JOB_DATASETS_MAINTENANCE` holds, and its config names the commit as `DFO_BUILD_COMMIT`. In an apis checkout, with the environment's values for the variables:

```sh
IMAGE=$(gcloud run jobs describe "$JOB_DATASETS_MAINTENANCE" --region="$REGION" \
  --project="$PROJECT_ID" --format='value(template.template.containers[0].image)')
COMMIT=$(docker buildx imagetools inspect "$IMAGE" --format '{{json .Image}}' |
  jq -r '(if has("config") then . else ."linux/amd64" end).config.Env[]
    | select(startswith("DFO_BUILD_COMMIT=")) | sub("^DFO_BUILD_COMMIT="; "")')
git checkout --detach "$COMMIT"
RELEASE=$(gzip -dc src/dfo_apis/stores/specs/taxonomy/cutover.json.gz | jq -r .release)
```

The commit must have `src/dfo_apis/maintenance/identity_snapshot.py`. When the environment serves an older image, point the job at the new one for the run and back afterwards, as [Frame1 conversion before the decode cap](#frame1-conversion-before-the-decode-cap) does, and read `IMAGE` while it is on the new one. The other two collectors take the label as `--release`, and the assembler refuses a part that names another.

Each part goes to a new `gs://` object that its job's account can create, or to a new local file. A local file in a Cloud Run job is lost when the job ends. dfo-infra's v2 branch defines these jobs and grants:

- apis: `JOB_DATASETS_MAINTENANCE` runs as the apis runtime account, which can create objects in the working bucket, `DATASETS_ARTIFACT_BUCKET_WORKING`. That bucket's 30-day lifecycle rule removes the part. The collector also reads `ai`'s frame bucket, `$PROJECT_ID-ai-materialisation-store`, which needs `datasets_backfill_reads_ai_frames` set to `true` in the environment's apis stack ([Cited frames](#cited-frames)). It is `false` by default and no environment sets it.
- `ai`: no job of its own is defined. The `$SERVICE_AI-cited-frames-export` job runs `python` as `ai`'s runtime account with `ai`'s database settings, and that account can create objects in the frame bucket. Its arguments can name this module, once the job is on an image that has it. [Cited frames](#cited-frames) shows how to point the job at an image.
- website: the Library share check job runs as the website's runtime account. In v2 that is `dfo-v2-website-library-share-check`, which `gcloud run jobs describe` finds once dfo-infra's v2 website root is applied. `reference_parts.tf` in an environment's website root lets the account create objects under `website-identity-references/` in the working bucket and nowhere else. The bucket's 30-day lifecycle rule removes the part. The environment has that grant when the check below prints the prefix. When it prints nothing, apply a website root that has the file before the run. Add no grant by hand: without the prefix condition, the public website's account could create objects anywhere in the bucket. The job's image must have `dist/collect-identity-references.cjs`. No deploy moves the v2 job's image, so point it at the website service's image before the run, as the root's `README.md` shows under "Stored-reference collector". The v2 deploy leaves `LIBRARY_SHARE_CHECK_JOB_WEBSITE` unset, so set it to the job's name.

Check the website's grant:

```sh
gcloud storage buckets get-iam-policy "gs://$DATASETS_ARTIFACT_BUCKET_WORKING" --format=json | grep website-identity-references
```

Then run the three collectors:

```sh
AI_BUCKET="$PROJECT_ID-ai-materialisation-store"
WEBSITE_PARTS="gs://$DATASETS_ARTIFACT_BUCKET_WORKING/website-identity-references"
RUN="identity-$(date -u +%Y%m%dT%H%M%SZ)"
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" --wait \
  --args=admin,collect-identity-references,--ai-bucket=$AI_BUCKET,--out=gs://$DATASETS_ARTIFACT_BUCKET_WORKING/maintenance-inputs/$RUN/apis.jsonl
gcloud run jobs execute "$SERVICE_AI-cited-frames-export" --region="$REGION" --project="$PROJECT_ID" --wait \
  --args=-m,harness.identity_references_export,--release,$RELEASE,--out,gs://$AI_BUCKET/exports/identity-references/$RUN/ai.jsonl
gcloud run jobs execute "$LIBRARY_SHARE_CHECK_JOB_WEBSITE" --region="$REGION" --project="$PROJECT_ID" --wait \
  --args=dist/collect-identity-references.cjs,--release,$RELEASE,--out,$WEBSITE_PARTS/$RUN/website.jsonl
```

dfo-ai's `deploy/README.md` describes its command under "Identity reference export", and dfo-website's `docs/development.md` describes its own under "Identity reference collector". Download the parts to a private workspace, join them offline, and rehearse the result:

```sh
uv run python -m scripts.identity_assemble apis.jsonl ai.jsonl website.jsonl --out snapshot.json
uv run python -m scripts.identity_pilot snapshot.json > pilot-report.json
```

The assembler refuses parts whose counts differ from their lines, that leave a source uncounted, or that name another release than the packaged cutover taxonomy. It also refuses an id found in a column's text that no reference names, unless `--accept-unextracted ID` passes it, and its summary lists each accepted id with its columns. It treats a version no reference names in the same way. The refusal gives it as `<id>@<version>` where the version directly follows its id, as in a link or in a JSON object whose `content_version` is the member after the id, and alone otherwise. A version standing alone counts as named when any reference has that version, even under another id. The refusal names each store and column that holds the value, or the store alone when its part does not state the columns, and one acceptance covers them all. Look the value up there. Extend that service's collector when it is a stored reference, and pass it with its exact value when it is none, such as an address a person pasted:

```sh
uv run python -m scripts.identity_assemble apis.jsonl ai.jsonl website.jsonl --out snapshot.json \
  --accept-unextracted spec_11111111111111111111111111111111 \
  --accept-unextracted-version spec_22222222222222222222222222222222@cv_33333333333333333333333333333333
```

The summary counts the references left out because their id is recorded at identity version 2, the references with no definition, the groupbys, and the retired collections. It lists the ids whose only definition is outside the registry, which `admin load-id-map` refuses as `source_missing`, and under `no_bare_reference` the ids that get no mapping because every reference to them is grouped, cut or of unknown options. `columns_not_searched` gives the reason of each column a collector's role could not read. The assembler refuses any but those of the apis and website migration tables, unless `--accept-ungranted STORE.COLUMN` passes it.

Some findings do not stop the assembler. It lists them in the summary under `reported_without_stopping`, each with a count, and prints a line for each to stderr at the end. Read the lists whose count is not 0:

- `cached_only`: what only a cached answer holds. The answers expire within 168 hours, and `latest_expiry` gives when the last one does.
- `unnamed_frames`: the frame objects in `ai`'s bucket that no reference names. apis has no record of the id, or none of it at that version, so it cannot serve what the name states. An id or version that a column also holds unnamed still stops the assembler. This is no list of files to delete: a derived frame's object can hold the only copy of its op-spec.
- `usage_log`: the ids and versions in the website's `event.props` that no reference names, and under `references` the number of ids in that column, repeats included. Nothing opens a dataset from an event.
- `identity_v2_versions`: the versions that passed because the id before them is recorded at identity version 2, or because the version is one of another dataset at identity version 2. Check that each belongs to that id, since a text can put a version after another id.
- `computed_frames`: the digests of computed frames that the apis collector left out of its search, by column: the result of an analysis in `datasets.analysis_answer.body`, and the frame of each component of a composite in the trace of its version (`datasets.version_record.immutable_body` and `trace`, `datasets.v2_version.manifest`). Each has the form of a dataset version and names none, since a component's frame is composed in memory and never stored. Any other unnamed version in those columns still stops the assembler.
- `definitions_withheld`: the ids whose definition a collector left out because it could hold a person's words, without those recorded at identity version 2. `undefined` lists those of them that no part defines, which the rehearsal holds.
- `gone_objects`: the mint and anchor records that were listed and then missing at their read, with the ids and versions in their names. No lifecycle rule deletes from `ai`'s frame bucket, so someone deleted them during the run. The name of an anchor record holds no id. An id or version in such a name that no reference names stops the assembler. Run the apis collector again when the count is not 0.
- `absent`: the sources whose table the database lacks. Only the two retired collection tables, `ai`'s `plan_rewrite_backup`, and the sources of the `uncreated` tables can be, and the assembler refuses any other. The snapshot states them too, beside the inventory that counts each as 0.
- `uncreated`: the tables that no applied migration has created yet, each with the migration that creates it. A database that serves version 1 alone lacks all those of the migrations numbered from 1000, such as `datasets.memo` and `presentation.v2_component`. After the cutover the count must be 0.
- `unlisted`: the tables the Datasets and Presentation databases have that no migration leaves there. Their columns were searched like any other. Find out who made each one.

No collector reads `ai`'s definition bucket, `$PROJECT_ID-ai-definition-store`, which the summary names under `not_read`. It holds the definition of each dataset an `ai` search wrote, and its lifecycle rule deletes an object after 30 days. An id that only this bucket holds gets no mapping.

The assembler refuses a database or bucket that gives no reference, and one of whose distinct ids the Datasets database has recorded fewer than half, since a collector pointed at the wrong environment gives the same. The refusal names it as `STORE.DATABASE`, such as `apis.ai_bucket`. Check the collector's settings, and pass one that is right with `--accept-store STORE.DATABASE`.

Every run prints the share of each to stderr, such as `ai.public: 19 of 19 ids known`, and the summary holds it under `store_shares`. Read it on a run that passes too: an id is a hash of its definition, so a question asked in two environments has one id in both, and a store of one or two ids passes with one such id. The share counts ids recorded at either identity version. It leaves out `ops_` ids unless the store has no other, since apis can lack a record of a derived frame that `ai` holds.

`ai`'s `plan_rewrite_backup.row` keeps the rows a rewrite replaced. In an environment converted to identity version 2 before the export, it still names the datasets the conversion refused, and those ids stay unmapped.

The map proves the dataset of an old id and not the version stored beside it, which can be a grouped or cut frame. The summary lists the pairs whose options no store states under `options_unknown`. Whatever rewrites stored pairs must not treat those as plain.

A grouped link does not carry over: the id map has one target for an old id, and `admin load-id-map` and `admin migrate-pins` both leave grouped versions out. `GET /v2/datasets/{old id}/versions/{grouped version}` answers `404 not_found`. Where the map has the old id, `next` names `GET /v2/datasets/{new id}`, the whole dataset without the grouping. A version 1 link that states the grouping in its query answers `410 route_removed` once its tombstone group is on. The rehearsal holds every grouped reference, since no command writes the row digests it would compare. It prints a line to stderr with the number of grouped references and of the distinct versions they name, in all and by source, and its report has the same under `grouped`. A `rendering_name` or `version_records` count is of apis's own records, and the other sources hold what a reader or a service saved. A reference whose options are unknown can be grouped too, and is counted under `options_unknown` alone.

Read `collisions` in the rehearsal's report before `admin load-id-map`. Each entry lists old ids that import to one dataset. The rehearsal holds them as `merge_unverified` unless the snapshot states evidence that their rows are equal, and no command writes that evidence. When the list is not empty, build the old ids of each entry on one release and compare their rows before the map is loaded. A held id gets no mapping, and `POST /v2/datasets` answers an import of it with `422 merge_unverified`.

The assembler also stops when no version 1 reference is left, as in an environment whose every dataset is at identity version 2. Nothing needs an import there, so it writes no snapshot and no flag passes it.

Two more findings stop the assembler until their count is accepted. `--accept-options-unknown COUNT` passes the references whose rendering options no store states. The refusal lists each pair with the count of its references in each source. A pair is there because no version record, rendering name or mint record of apis has it. First check that the apis part read this environment's databases and `ai` bucket, since a wrong bucket loses every mint record. Then look the pair up in the sources named: a pair apis can still open points to a record the collector missed, so extend the collector. Accept the count when apis has no record of the pairs left. The rehearsal gives each the outcome `options_unknown`, which neither holds nor publishes it and leaves the other references to its id alone. `--accept-other-ids SOURCE=COUNT` passes the rows of one source that name no `spec_`, `ops_` or `col_` id. The part holds no such value, so read the rows in the store first. No store holds a row hash, so the rehearsal holds every groupby (`placement_error`) and every merge of ids that are not verified as index placements (`merge_unverified`), and its report counts both under `held`.

`admin prove-ops --bucket BUCKET --snapshot OBJECT --snapshot-sha256 HEX --map` proves each stored recipe of an `ops_` reference against the version 2 datasets its roots map to, and needs each root's `spec_` mapping and a head built under the serving release. It reads the types of ranked places from the graph, as a build does, so it takes the same `DATASETS_GRAPH_BASE_URL`, `DATASETS_SDMX_BASE_URL` and `ORIGIN_CATALOGUE_URI` the job's `render-ahead` reads. A recipe that ranks with no limit stays unproven as `parameter`, since a version 2 rank always keeps at most `limit` members. It runs each stored recipe over the columns its own roots asked for and by version 1's rule for group totals, so a recipe whose figures the version 2 build changes stays unproven as `rows_differ`. It checks rows again on every run, writes one `datasets.ops_proof` row per normal form the first time that form is proven, and writes each proven `ops_` id's redirect in the same run, building nothing. It writes a redirect only for an id the rehearsal would map: an `ops_` reference made with an option other than a rendering leaves its id unmapped, and the report names it `held`. When an earlier run's redirect of such an id stands, the run leaves it, names it `held_mapped` and lists its target under `held_mapped`, and exits 1 so an operator decides. The `redirects` member of its report names what each write did: `loaded`, `already_present`, `held`, or `recipes_changed`, `unproven`, `conflicting` or `held_mapped`, which exit 1. A bare `ops_` id the run leaves unproven gets no redirect, and the run exits 1 while any is left. The `datasets_ops_proved` line gives `found`, `completed` and `left`. Without `--map` the run writes no redirect, and `--dry-run` counts the recipes and writes nothing.

`admin load-id-map --bucket BUCKET --report OBJECT --report-sha256 HEX --snapshot OBJECT --snapshot-sha256 HEX` maps only an old id whose every reference the rehearsal report marks `publishable` with one target. It refuses a report whose `snapshot_sha256` differs from the snapshot's SHA-256. A `spec_` id maps once its version 1 definition imports to the target. The load writes no `ops_` mapping: an `ops_` id counts as `already_present` when `admin prove-ops --map` wrote its redirect, and as `unproven` when the report marks it `publishable` and the map has no redirect, which exits 1. An `ops_` id the rehearsal holds is set aside like any other held id, and a load of that report after `prove-ops --map` mapped the id counts it as `conflicting` and exits 1. To load again, run the rehearsal with `--ops-outcomes` over the `prove-ops` report first. The `datasets_id_map_loaded` line counts under `no_bare_reference` the ids no reference names bare, and `datasets_id_map_no_bare_reference` lines list them.

`admin load-id-map` alone writes and replaces `datasets.held_id` records, each with the import digest of the image it runs (`IdentityRules.import_digest`), and refuses a rehearsal made under another cutover taxonomy or other aliases (`rehearsal_taxonomy_differs`). Route 5's import form answers a record's reason whatever its digest. A stale record, one whose digest differs from the image's, still serves, and means the registry rehearsal must run again under the image's taxonomy. Every deploy except a rollback runs `python -m dfo_apis.stores.specs.held_digests` on the new image as an execution of the datasets migration job, after the migrations. It writes a `datasets_held_digest_stale` line per stale digest, naming both digests and the count, and a `datasets_held_digests_checked` line whose `stale_ids` counts every stale record, then exits 3. The deploy step reads that exit status, writes a warning and a job-summary line naming the execution, and goes on. Run the rehearsal under the new image's taxonomy and load it to clear them. A store the check cannot read exits 4 and fails the deploy. A service that mounts the `/v2` datasets or jobs routes writes the same lines at startup, whatever `DFO_V2_IDENTITY` says.

The same execution first checks the new image's alias table (`taxonomy/aliases.json`) against the store. A first name never changes, so no name a stored definition contains is ever an alias key (`src/dfo_apis/stores/specs/README.md` gives the rule and the authoring checks that come first). The check reads every registry definition, of either identity version, and every definition row. For each alias key some document contains, it writes a `datasets_alias_key_held` `ERROR` line with `code` `alias_key_held`, the key, the first name the row maps it to, the count of documents and up to 20 of their ids. It then exits 5, and the deploy fails before traffic moves. The remedy is to remove the row, and the two names then keep two ids. An empty table reads nothing.

Both commands read their files from a bucket, as objects pinned by the SHA-256 of their bytes, and refuse an object that is absent (`unreadable`) or has other bytes (`digest_mismatch`) on one `datasets_maintenance_failed` line, exit 1, before the database opens. The maintenance job's identity reads the working bucket (`DATASETS_ARTIFACT_BUCKET_WORKING`, for example `v2-fin-observatory-datasets-working`), so copy the rehearsal there under `maintenance-inputs/`. The bucket's 30-day lifecycle rule removes the copies, and `sweep` lists only `sha256:` names, so it does not report them:

```sh
: "${DATASETS_ARTIFACT_BUCKET_WORKING:?set DATASETS_ARTIFACT_BUCKET_WORKING to the working bucket of the environment}"
INPUTS="gs://$DATASETS_ARTIFACT_BUCKET_WORKING/maintenance-inputs/identity-$(date -u +%Y%m%dT%H%M%SZ)"
gcloud storage cp pilot-report.json "$INPUTS/pilot-report.json"
gcloud storage cp snapshot.json "$INPUTS/snapshot.json"
REPORT_SHA256=$(shasum -a 256 pilot-report.json | cut -d' ' -f1)
SNAPSHOT_SHA256=$(shasum -a 256 snapshot.json | cut -d' ' -f1)
PREFIX=${INPUTS#gs://$DATASETS_ARTIFACT_BUCKET_WORKING/}
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=admin,load-id-map,--bucket=$DATASETS_ARTIFACT_BUCKET_WORKING,--report=$PREFIX/pilot-report.json,--report-sha256=$REPORT_SHA256,--snapshot=$PREFIX/snapshot.json,--snapshot-sha256=$SNAPSHOT_SHA256
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=admin,prove-ops,--bucket=$DATASETS_ARTIFACT_BUCKET_WORKING,--snapshot=$PREFIX/snapshot.json,--snapshot-sha256=$SNAPSHOT_SHA256,--map
```

`prove-ops` prints its report to the execution's logs. Both commands run whatever `DFO_V2_IDENTITY` says, and both register version 2 definitions, with the setting off too. The first one registered ends the way back to an image from before `/v2` for good (`v2_definitions_present`, under [Roll back](#roll-back)), so take that decision before `admin load-id-map`. Neither command refuses for it. Each ends with a `datasets_way_back_ended` warning, with the count under `definitions`, while the store holds any. They run in three steps:

1. `admin load-id-map` maps the `spec_` ids and exits 0 when it refuses none. A rehearsal run without `prove-ops` outcomes sets every `ops_` id aside as `placement_error`, so this pass counts each under `held_loaded` and none under `unproven`. An exit of 1 here means a refused mapping: read `conflicting` and `source_missing`.
1. Build the root heads of the `ops_` recipes under the serving release.
1. `admin prove-ops --map` proves the recipes and writes each proven `ops_` id's redirect. It exits 1 while any bare `ops_` id is unproven. A second run writes nothing for an id already mapped.

### Definition rows stored in another form

An identity version 2 definition row is stored in another form when its payload canonicalises to its key under the identity rules while its own RFC 8785 bytes hash to another id, for example recipients out of order or a definition in Search's engine form. Any store where identity version 2 was on with route 4 mounted can hold such rows, since route 4 writes the rows an answer names whatever `DFO_V2_DEFINITION_ROWS` says, and a revision of `SERVICE_APIS` whose route 4 writes a row without the canonical check in `naming.Named.put` writes them.

The routes read such a row as no row. `GET /v2/datasets/{id}`, an edit naming the id as its base, and a route 8 build that promotes it answer `404 dataset_unknown` when no registered dataset stands for the id, write one error line naming the definition row and the id, and serve none of its bytes. A row that defines no dataset at all, one whose definition hashes to another id or that the grammar does not read, reads the same way.

Search reads a row that defines no dataset as no row too. With `DFO_V2_DEFINITION_ROWS` on, an answer to `POST /api/search/resolve` that names such an id without minting it, as a cached answer does, answers `503 service_unavailable`, retryable, unless the registry holds the id, and the streamed form ends with that error event. Search writes one `definition_row_missing` error line naming the id. Every cached answer naming such a row fails this way until its cache entry expires or is rebuilt, and the repair's delete leaves it failing the same way, so the operator reads `deleted` in the repair's dry run before `DFO_V2_DEFINITION_ROWS` goes on for v1 traffic.

Three things rewrite a row to its canonical form: an answer that names the dataset through route 4 (`naming.Named.put`), Search's confirm of an id an answer names without minting it (`definition_rows.confirm_definitions`), and `admin repair-definition-rows`. A route 8 read, an edit and a build write no row. An id that only a saved link names therefore stays unknown until the repair runs, so the repair runs once on each store where identity version 2 was on with route 4 mounted, after every revision that writes rows in another form has stopped serving. Run it with `--dry-run` first:

```sh
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=admin,repair-definition-rows,--dry-run
```

Then run it again without the flag:

```sh
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=admin,repair-definition-rows
```

The repair checks every identity version 2 row, expired or not, in batches of 500 rows, one transaction each. It rewrites a row whose canonical form under the current rules hashes to its key to that form, keeping its expiry, and deletes a row that defines no dataset. It also counts the datasets with a stored derived definition, in the registry or in a row, past the step bounds the published derived schema states, such as `last: 20000`. Such a dataset still reads, with a body that schema refuses, and no build of it compiles. The run writes one error line naming each. It writes one `datasets_definition_rows_repaired` line with `checked`, `rewritten`, `deleted`, `derived_out_of_bounds` and `dry_run`. `--dry-run` writes nothing and counts the same. A row another transaction holds is skipped and checked on the next run, and a second run rewrites and deletes nothing. The command exits 0 once every row is checked, out-of-bounds derived definitions included, whatever `DFO_V2_IDENTITY` says.

### Database errors in the logs

A migration or a `datasets-maintenance` task that Postgres refuses prints the error's type, its SQLSTATE, the schema, table, column and constraint names, the step and the frames, and no value of the row (`dfo_data_tools.platform.telemetry.job_output`). The connection drops the error's message, detail and statement as the driver reads them (`dfo_apis.stores.database.connection`), so the services' logs hold none of them either. An error with no named object, such as `42501` (permission denied) or `42601` (syntax), is read from its SQLSTATE and the frames. For a migration such an error (`42704`, `22007`, `P0001`) leaves only the file and the SQLSTATE. To find the statement, run the file in `psql` between `BEGIN` and `ROLLBACK`, with `\set ON_ERROR_STOP on`, on a copy of the database, or on the instance itself while the services are closed. `psql` prints row values to that terminal, so paste its output nowhere. Work on a copy of the file, and first replace `{{RUNTIME_DB_USER}}` and `{{WORKER_DB_USER}}` in it with the role names the migration job has in `DATASET_STORE_RUNTIME_DB_USER` and `DATASET_STORE_WORKER_DB_USER`, or in `PRESENTATION_STORE_RUNTIME_DB_USER` for a presentation file, as `migrate` does. To find the rows, read the constraint's rule with `SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'NAME'` and select the rows of the table that break it. A line with a `share_digest`, a `component_digest`, a `page_digest`, a `holder_digest` or a `digest` names a row by the id of a share or a component, since anyone who has the id can read it: `encode(sha256(convert_to(KEY, 'UTF8')), 'hex')` starts with the digest. A share's digest has 4 hex digits and any other 16 ([find a holder](#find-a-holder-from-its-digest)). A `holder_digest` is the share's digest and the slot, as `DIGEST slot N`.

The database server writes its own log, which quotes rows. By default it logs a refused row's `DETAIL` and the statement, and `log_error_verbosity=terse` still leaves the statement and messages such as `invalid input syntax for type integer: "..."`. So before the cutover's first migration, set `log_min_messages=fatal` and `log_min_error_statement=panic` on the production instance, and leave `log_statement`, `log_min_duration_statement` and pgAudit unset. Neither flag restarts the instance. While they are set, the server logs only failed logins and lost sessions for every service, so the jobs' own lines are the record of an error. `gcloud sql instances patch --database-flags` replaces the whole list, so first save it with `gcloud sql instances describe INSTANCE --project="$PROJECT_ID" --format='json(settings.databaseFlags)'`, then patch with every saved flag and these two. Check them with `SHOW log_min_messages` and `SHOW log_min_error_statement` in a new session. When the last migration, backfill and conversion has finished, patch again with the saved list alone, and check that both read `warning` and `error`, the defaults. Apply no dfo-infra change to the `platform` stack in between, since Terraform owns the list and puts it back.

Query Insights stores the text of statements, which holds no row's value: every migration, backfill and admin command sends values as parameters, and the literals in their text are constants of this repository and the runtime roles' names.

### The identity version 2 setting

`/api` gives out version 1 definitions and `/v2` gives out version 2, in one process and whatever `DFO_V2_IDENTITY` says. The setting decides one thing: whether the `/v2` routes of the apis service take the two requests that store new version 2 definitions, `POST /v2/datasets` and a question to `POST /v2/search/resolve`.

| Request | On | Off |
| :------ | :- | :-- |
| `POST /v2/datasets` | served | not a route, and absent from `/v2/openapi.json` |
| `POST /v2/search/resolve` with a question or parts | served | `503 service_unavailable`, `Retry-After: 3600` |
| `POST /v2/search/resolve` with a `base` | served | served, with no edits and no alternative that names another dataset |
| The options of a dataset | served with their edits | served with no edits |
| Every other `/v2` route | served | served |
| Every `/api` route | version 1 | version 1 |

Builds, file jobs and the daily refresh of version 2 datasets run with the setting on or off. So do the maintenance commands, and `admin load-id-map` and `admin prove-ops` register version 2 definitions with it off too. `/api/datasets` refuses a posted version 2 definition with `400 request_invalid` either way.

dfo-infra holds the value in `v2_settings` of the apis stack's `env.auto.tfvars`, and gives the same map to the apis service, the worker and every job. Only the service's `/v2` routes read it.

Production's map goes on in two edits, each merged to `main` by itself, the second after the first has applied. The first copies `infra/dfo-prod/apis/v2-on.tfvars` with `DFO_V2_DEFINITION_ROWS`, `DFO_V2_IDENTITY`, and `DFO_V2_LIVE_SLOT_PASS` still `"false"`, since the checks below run while the rest of `/v2` is on. The second turns those three on. After that, dfo-infra's check accepts two ways back: `DFO_V2_IDENTITY` off alone, or every setting off. It refuses any other mix, and an edit that skips the first step.

`DFO_V2_LIVE_SLOT_PASS` goes on with it, in the same edit. That setting decides how a live chart in a share moves to newer data, once the chart draws a `/v2` version:

- On, the share keeps the version it shows, through a hold of its own, and a job moves the chart after each build of its dataset. A reader gets the stored chart and waits for no check. The daily `reconcile-slot-holds` run also builds the stale datasets that only live shares read.
- Off, no job moves the chart. A read checks for newer data itself, and `reconcile-slot-holds` ends the shares' holds, after it has kept each shown version for the chart.

The apis service, the worker and the maintenance job all read it, and it counts only while `DFO_V2_KEEPING` is on: a service with the first on and the second off does not start. A live chart on an `/api` version is checked on each read either way. It goes on before the first pass of the [cited frames](#cited-frames) cutover, since the backfill and the gate ask for a share's hold only while it is on.

Before the two go on, check six things:

1. The image that serves gives each surface its own version. In an image without `src/dfo_apis/stores/specs/issued.py`, `/api` follows the setting: with it on, `/api` search gives out version 2 definitions that `POST /api/datasets` refuses. With `SERVING` set to the full commit in the service's `x-dfo-commit` header, this must print `each surface has its own version`:

   ```sh
   git cat-file -e "${SERVING:?set SERVING to the commit that serves}:src/dfo_apis/stores/specs/issued.py" && echo "each surface has its own version"
   ```

1. The image that serves compares what datasets hold, since one content has different ids on the two surfaces. From the first commit that states this protection, no rollback goes below that commit while a figure is withheld (`withheld_contents_present`, under [Roll back](#roll-back)). So the first `/v2` release in production has to state the protection, and [a second release that states it](takedown.md#a-way-back-before-the-first-takedown) has to serve before the first takedown there. This must print `contents are compared`, then that first commit:

   ```sh
   git grep -q '^HONOURS = "withdrawn_contents"$' "${SERVING:?set SERVING to the commit that serves}" -- src && echo "contents are compared"
   git log --reverse --format=%H -S'HONOURS = "withdrawn_contents"' "$SERVING" -- src | sed -n 1p
   ```

1. `DFO_V2_MOUNT_DATASETS` and `DFO_V2_MOUNT_SEARCH` are on, or the setting opens nothing.
1. In a store where the repair is owed, `admin repair-definition-rows --dry-run` reads `rewritten` 0 and `deleted` 0 ([Definition rows stored in another form](#definition-rows-stored-in-another-form)).
1. The way back to an image from before `/v2` is given up. The first definition registered ends it for good (`v2_definitions_present`, under [Roll back](#roll-back)). `/v2` also answers questions from every caller from then on, and each can call a model.
1. `DFO_V2_KEEPING` is on, or goes on in the same edit, and the live shares are settled. This run, on the image that serves and with `DFO_V2_LIVE_SLOT_PASS` still off, must exit 0 with a `datasets_slot_holds_reconciled` line whose `failed` is 0:

   ```sh
   gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
     --wait --args=reconcile-slot-holds
   ```

Then set `DFO_V2_IDENTITY` and `DFO_V2_LIVE_SLOT_PASS` to `"true"` in `v2_settings`, `infra/dfo-prod/apis/env.auto.tfvars` for production. In production, set `DFO_V2_DEFINITION_ROWS` to `"true"` in the same edit, once the repair's dry run has read 0 and 0. Merge that edit, and let its apply finish. The apply gives the apis service and the worker a new revision each, on the image they run, and updates every job. Read both settings where they run:

```sh
identity_setting() {
  for SERVICE in "$SERVICE_APIS" "$SERVICE_WORKER"; do
    gcloud run services describe "$SERVICE" --region="$REGION" --project="$PROJECT_ID" --format=json |
      jq -r '"\(.metadata.name) created \(.status.latestCreatedRevisionName) ready \(.status.latestReadyRevisionName) serving \([.status.traffic[] | select((.percent // 0) > 0) | "\(.revisionName) \(.percent)%"] | join(", ")) \([.spec.template.spec.containers[].env[]? | select(.name == "DFO_V2_IDENTITY" or .name == "DFO_V2_LIVE_SLOT_PASS") | "\(.name)=\(.value)"] | sort | join(" "))"'
  done
  gcloud run jobs describe "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" --format=json |
    jq -r '"\(.metadata.name) \([.spec.template.spec.template.spec.containers[].env[]? | select(.name == "DFO_V2_IDENTITY" or .name == "DFO_V2_LIVE_SLOT_PASS") | "\(.name)=\(.value)"] | sort | join(" "))"'
}
identity_setting
```

All three lines must end in `DFO_V2_IDENTITY=true DFO_V2_LIVE_SLOT_PASS=true`, and each service must name one revision as created, ready and serving at 100%. Then run `reconcile-slot-holds` again with the command above, so that every live share takes its hold, and require exit 0. After that it runs daily, on the schedule that `datasets_reconcile_slot_holds_schedule_enabled` turns on in the same file. Nothing changes for a caller of `/api`. `DFO_V2_IDENTITY` goes on before the first client that stores through `/v2`: the `/v2` release of `ai`, and the website's `V2_SEARCH_ENABLED`. Those clients then move on their own days.

On the way back both stay on. The `ai` release before `/v2` and the website's `/api` pages search and build at version 1 whatever `DFO_V2_IDENTITY` says, so each client goes back alone. "A rollback after the `/v2` revision has served", under [Cited frames](#cited-frames), gives `ai`'s steps. Three cases need more:

- To stop new version 2 definitions, turn `DFO_V2_IDENTITY` off once no client stores through `/v2`. With the `/v2` release of `ai` still serving, Studio's search and new cards fail, and a conversation not yet converted to `/v2` does not open. With the website's `V2_SEARCH_ENABLED` still on, its search fails. Stored datasets, component pages and citation links go on working, and nothing is lost.
- Before a rollback of apis to a `/v2` image without `issued.py`, first move `ai` and the website back to `/api`, then turn `DFO_V2_IDENTITY` off. In such an image one value cannot serve both surfaces, and with it off the image neither builds nor refreshes a version 2 dataset.
- Before a rollback of apis below `/v2`, turn both off with every other `DFO_V2_` switch ([Roll back](#roll-back)). The check refuses that rollback once the store holds a version 2 definition.

### Cited frames

`admin cited-frames-gate --ai-bucket BUCKET --conversation-export NAME --sha256 HEX [--accept DATASET_ID@VERSION_ID=REASON]... [--accept-shortfall CODE]...` writes nothing and classes every pair of live pins, live references and `ai`'s conversation export. It refuses an export whose bytes do not hash to `HEX`, whose pair count differs from its lines, or that is more than 24 hours old. A pair passes only as `kept`: its version, the one its `pinned_version_map` row names or its own v2 version, has `kept_at`, no withdrawal of it or an input, a live `hold` row of every holder its live citers need, and every object its `files` record in the pinned bucket, the xlsx and the bundle included. A live citer is a pin with a live holder, a live reference, or a conversation role other than `requested`. A card head cites the pair its latest revision draws, under its `component` holder. A live share slot cites the pair it serves, its check's or else its card's, under the slot's holder while the slot pass keeps the slot (`DFO_V2_LIVE_SLOT_PASS` on and the card's frame a v2 version of its dataset), and under no holder of its own otherwise, since a settle of such a slot ends every hold of its holder. A slot serving a frame other than its card's also cites the card's frame, which a read draws `stale` when the served frame cannot be drawn, under the card's `component` holder. The holders needed are the union over the live citers: each live-holder pin's holders; a live reference's own holder, a component's, which `pins.release_pin` ends, or a slot's, which the slot's next switch or the share's delete ends; and the `pin` holder `cited-frames`, which no door releases, for a conversation role other than `requested` and for a reference with no holder of its own. So a pair a pin and a conversation both cite needs the pin's holders and `cited-frames`. A kept version that lost any of those objects fails as `objects_missing`, naming each object, and the backfill does not restore it. An unkept version needs only its Parquet, CSV and codebook in the working bucket: when the keep finds its xlsx or bundle gone, it drops that file from the version's record and writes its file job again, which `admin backfill-cited-frames` dispatches once the keep commits. A pair no live citer names is excluded after the derived and revoked checks and before its version is read, as `requested_only` (only a card's write requested it) or `holder_gone` (every component that made its pins is gone), and the backfill leaves it. A pair is also excluded by rule as `derived_frame` or `revoked`, or, when only the export names it, as `never_served` or `aged_out` (no v1 location is servable today and `ai`'s frame bucket has no frame of it). Any other class fails. `imported`, `v2_version` and `kept_unheld` are servable versions the backfill has not kept for the pair's citers. `dataset_unmapped` is a pair a live citer names whose old id has no `spec_v1` mapping and no identity version 2 registration, so no v2 dataset can keep it. `pinned_in_apis` is a frame in apis' pinned bucket whose rows mint the old `cv_`, which `admin migrate-pins` keeps, and `rows_unproven` one with the bytes of its digest whose rows do not read as a canonical frame or mint another `cv_`. `v2_expired` is a version of the pair's own dataset past its expiry with no v1 record: a live citer reads `410`, and no backfill can restore it, since a fresh route 8 build can give other rows and another id. The owner may accept a `v2_expired` pair by name with `--accept DATASET_ID@VERSION_ID=REASON`, one flag per pair, and every `dataset_unmapped` pair at once with `--accept-shortfall dataset_unmapped`; no other class can be accepted, `objects_missing` and `rows_unproven` included. `--accept-shortfall` takes the same list on the gate, the backfill and `admin migrate-pins`: `dataset_unmapped`, `derived_frame` and `derived_rendering`. The gate writes one `datasets_cited_frame_failing` line per failing pair, one `datasets_cited_frame_accepted` line per accepted pair with its reason, and one `datasets_cited_frame_accept_unmatched` line per `--accept` that matched no `v2_expired` pair. The detail of a `kept_unheld` pair lists each holder with no live `hold` row, by a digest ([find a holder](#find-a-holder-from-its-digest)). The gate runs with `DFO_V2_IDENTITY` on or off, so its exit 0 says nothing of that setting. It refuses a baseline it cannot establish: an inventory with no pair (`inventory_empty`), and a `dataset_unmapped` pair while the id map has no `spec_v1` row, as before `admin load-id-map` has run (`id_map_empty`). A run that passes no pair while `--accept-shortfall` covers one proved nothing and refuses as `nothing_proven`. No flag accepts a refusal. Each accepted code writes one `datasets_maintenance_shortfall_accepted` line with what it covered, and a code that covered an item makes the summary line a `WARNING`. Each refusal writes one `datasets_maintenance_refused` line, and the `datasets_cited_frames_gate` line carries `found`, `completed`, `left`, `left_out_of_scope`, `shortfall_accepted`, `refused` and `exit_code`. It exits 0 only when every pair passes, is excluded or is accepted, every `--accept` matched a pair, so a stale accept list fails the gate, and no refusal stands.

`admin backfill-cited-frames` takes the same arguments, `--accept-shortfall` included, `--dry-run` and `--accept-blocked` besides, and runs after `admin migrate-pins`. It classes each pair as the gate does, acts on the pairs it can repair, and classes them again, so each pair ends in the class the gate gives it. Every pair a live citer names is kept for the holders the gate requires, so a reference's frame is held by its own holder. A slot's hold is placed by settling the slot under its lock, on the version it then serves. A `v2_expired` pair is left failing; the backfill takes the gate's `--accept` flags, and leaves the pairs they pass out of its failures. A pair with a servable version not yet kept for them (`imported`, `v2_version` or `kept_unheld`) is kept from that version's stored objects (`kept`), copied from the working bucket to the pinned bucket, with no read of `ai`'s bucket. A pair a live holder's pin cites with no servable version is kept from the copy `ai` keeps (`backfilled`), unless `migrate-pins` can keep it from apis' own pinned copy (`pinned_in_apis`); a pinned copy whose rows do not mint the old `cv_` (`rows_unproven`) leaves `ai`'s copy as the source. A kept version that lost an object in the pinned bucket ends `none` with the class `objects_missing`, and the gate fails it naming each object. Any other pair with no servable version is `imported`: its Parquet and CSV go to the working bucket, with an unkept version row, its file jobs and a `pinned_version_map` row, and the same run then keeps it for the holders its live citers need. An expired import is imported again, and an unexpired import that lost an object has it `placed_again`, each kept after. A pair the run cannot keep ends in a failing class, so the gate fails the cutover on it. A pair a live reference names takes none of the export's exclusions. Each pair is reported with its action and its final class on the `datasets_cited_frame_skipped` line when the class fails or the action was refused, and the `datasets_cited_frames_backfilled` line counts both. The command exits 1 when any final class fails the gate and no `--accept` or `--accept-shortfall` passes it, any action raised, or a refusal of the gate's (`inventory_empty`, `id_map_empty`, `nothing_proven`) stands. A refused `dataset_blocked` is a frame of a dataset a takedown blocked, whether the block stands or was lifted, and `--accept-blocked` takes it by name once [its values are compared](takedown.md#correct-the-source-and-lift-the-block). A refused `keep_in_flight` clears on a rerun once the keep copying that version ends. `kept_expired` is a kept version whose last `hold` ended more than 30 days ago, which the daily delete removes; a pair a pin with a live holder cites is kept again in place from `ai`'s copy, unless its canonical frame is in apis' pinned bucket: then it ends `pinned_in_apis` and `migrate-pins` keeps it. A pair no pin with a live holder cites, which `migrate-pins` never keeps, is kept again from `ai`'s copy, or from its v1 record's canonical frame in the pinned bucket when `ai` has no copy or its copy's rows do not mint the old `cv_`. The pair needs a v1 record and one of those frames, and fails otherwise. `withdrawn` is a version taken down while the pair's v1 record is not revoked, a state takedown does not leave, so it is read by hand. `--dry-run` names the action each pair would take beside its current class, an import with the keep that follows it, and writes nothing. The backfill and `admin migrate-pins` compute each version's figures under the served graph release, which each opens once at its start. With no release to open (`GRAPH_RELEASE_URI`), either exits 1 before the database opens, with `graph_release_unavailable` as the `reason` of its `datasets_maintenance_failed` line.

At the cutover, `ai` stops writing conversations while the backfill and the gate read its export. The gate and the backfill read live pins and live references from apis' stores on each run, so only the conversation export is a snapshot, and `ai`'s service writes the conversations it holds, on each Studio turn and card write. The backfill is safe to repeat. A pair that passes takes no action. A pair kept for some of its holders is kept for the holders it lacks. A pair it keeps from the same rows gets the same `cv_`, and an object an earlier run staged with the same bytes is kept as it is. So a second run over a later export acts only on the pairs that export adds, and the cutover runs in two passes, with `ai` closed for the second alone. Studio is then closed for the drain of 16 minutes, the lease check, the second pass's export and backfill, the gate, and `ai`'s deploy, which the v2 drill times. That deploy runs no gate of its own. A single pass would close it for the full backfill instead.

Two dfo-infra changes must be applied in the environment before the window. The apis stack must hold `datasets_backfill_reads_ai_frames` (`datasets_maintenance_job.tf`), set to `true` for the environment. The `ai` stack must hold the four harness maintenance jobs of `harness_maintenance_jobs.tf`: `$SERVICE_AI-plan-rewrite`, `$SERVICE_AI-price-key-rewrite`, `$SERVICE_AI-conversion-restore` and `$SERVICE_AI-cited-frames-export`. Both commands read `ai`'s frame bucket, `$PROJECT_ID-ai-materialisation-store`, as the apis runtime account, and `datasets_backfill_reads_ai_frames` grants that account `roles/storage.objectViewer` on it. dfo-infra's apply workflow applies each changed stack and each stack that calls a changed module, and an apply of the `ai` stack restores the invoker grant the close removes. So until `ai` reopens, merge no dfo-infra change to the `ai` stack or to a module it calls, apply the `ai` stack by hand nowhere, and deploy neither service but for the `ai` deploy below. Run `admin migrate-pins` before the first pass. The serving `ai` release has no `harness.cited_frames_export`, and `ai`'s deploy workflow builds an image only as it deploys it, so the first pass runs the export from the v2 environment's `ai` image, the one the v2 drill ran. Production's export job runs it from a copy in production's `ai` registry, by digest, and nothing is deployed. First check that the harness, the workspace packages it runs on and the lockfile are the same at that image's commit and at the release commit: in a dfo-ai checkout the `git diff --stat` below must print nothing. `services/` holds the harness and the three MCP services it depends on, and `packages/common` holds `common`, which the export's decoder imports (`harness.db.version_1` imports `common.apis.identity_view`). The block takes the image's commit from the service template and its digest from the latest ready revision, so it stops unless the latest created revision is the latest ready one, and the template is then the ready revision's. The loop after it must print the four job names. The job runs as `ai`'s runtime account, which has `roles/storage.objectCreator` on the frame bucket, and it reads `ai`'s database in one read-only transaction.

```sh
: "${PROJECT_ID:?set PROJECT_ID to the production project}" "${REGION:?set REGION to the region}" "${JOB_DATASETS_MAINTENANCE:?set JOB_DATASETS_MAINTENANCE to the maintenance job}"
: "${SERVICE_AI:?set SERVICE_AI to the ai service, NAMESPACE-ai}" "${AR_REPO:?set AR_REPO to the ai Artifact Registry repository}"
: "${V2_PROJECT_ID:?set V2_PROJECT_ID to the v2 project}" "${V2_SERVICE_AI:?set V2_SERVICE_AI to the v2 ai service}" "${RELEASE_COMMIT:?set RELEASE_COMMIT to the ai release commit}"
AI_BUCKET="$PROJECT_ID-ai-materialisation-store"
URL=$(gcloud run services describe "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" --format='value(status.url)')
V2_IMAGE= V2_DIGEST= V2_COMMIT=
V2_CREATED=$(gcloud run services describe "$V2_SERVICE_AI" --region="$REGION" --project="$V2_PROJECT_ID" --format='value(status.latestCreatedRevisionName)')
V2_REVISION=$(gcloud run services describe "$V2_SERVICE_AI" --region="$REGION" --project="$V2_PROJECT_ID" --format='value(status.latestReadyRevisionName)')
if [ -n "$V2_REVISION" ] && [ "$V2_CREATED" = "$V2_REVISION" ]; then
  V2_IMAGE=$(gcloud run services describe "$V2_SERVICE_AI" --region="$REGION" --project="$V2_PROJECT_ID" --format='value(spec.template.spec.containers[0].image)')
  V2_DIGEST=$(gcloud run revisions describe "$V2_REVISION" --region="$REGION" --project="$V2_PROJECT_ID" --format='value(status.imageDigest)')
  V2_DIGEST=${V2_DIGEST##*@}
  V2_COMMIT=${V2_IMAGE##*:}
  git fetch origin && git diff --stat "$V2_COMMIT" "$RELEASE_COMMIT" -- services packages/common uv.lock
else
  echo "stop: the latest created revision $V2_CREATED of $V2_SERVICE_AI is not its latest ready revision $V2_REVISION" >&2
fi
for JOB in plan-rewrite price-key-rewrite conversion-restore cited-frames-export; do
  gcloud run jobs describe "$SERVICE_AI-$JOB" --region="$REGION" --project="$PROJECT_ID" --format='value(metadata.name)'
done
```

With the diff empty and the four jobs present, and with the owner's approval, since both steps write to production, copy the image and point the export job at its digest:

```sh
AI_V2_TAG="$REGION-docker.pkg.dev/$PROJECT_ID/$AR_REPO/dfo-ai:cutover-export-$V2_COMMIT"
docker buildx imagetools create --tag "$AI_V2_TAG" "${V2_IMAGE%:*}@${V2_DIGEST:?run the block above until it prints no stop line}"
docker buildx imagetools inspect "$AI_V2_TAG" | grep -F "$V2_DIGEST"
gcloud run jobs update "$SERVICE_AI-cited-frames-export" --image="${AI_V2_TAG%:*}@$V2_DIGEST" \
  --region="$REGION" --project="$PROJECT_ID"
```

The export job's default arguments print its usage and write nothing, so each pass passes the module and `--bucket`. The execution's log prints the object it wrote and its SHA-256, and the pass reads both from the log of the one execution that started after it began. `export_pass` below runs the export, reads the two values into `EXPORT`, `NAME` and `SHA256`, and stops when the execution fails, its log lacks either line, or another execution's lines appear beside it. Cloud Logging can take a minute to show the lines, so it reads the log for up to two minutes.

```sh
export_pass() {
  START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  gcloud run jobs execute "$SERVICE_AI-cited-frames-export" --region="$REGION" --project="$PROJECT_ID" \
    --wait --args=-m,harness.cited_frames_export,--bucket,$AI_BUCKET || return 1
  EXPORT= SHA256=
  for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
    LOG=$(gcloud logging read "resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"$SERVICE_AI-cited-frames-export\" AND timestamp>=\"$START\" AND (textPayload:\"object: \" OR textPayload:\"sha256: \")" \
      --project="$PROJECT_ID" --format='value(textPayload)')
    EXPORT=$(printf '%s\n' "$LOG" | sed -n 's/^object: //p')
    SHA256=$(printf '%s\n' "$LOG" | sed -n 's/^sha256: //p')
    [ -n "$EXPORT" ] && [ -n "$SHA256" ] && break
    sleep 10
  done
  [ -n "$EXPORT" ] && [ -n "$SHA256" ] || { echo "no object or sha256 line since $START" >&2; return 1; }
  [ "$(printf '%s\n' "$EXPORT" | wc -l)" -eq 1 ] || { echo "more than one export since $START: $EXPORT" >&2; return 1; }
  NAME=${EXPORT#gs://$AI_BUCKET/}
  echo "export $EXPORT sha256 $SHA256"
}
```

Each pass runs the backfill on its export within 24 hours of it. Add the owner's `--accept` and `--accept-shortfall` flags to `--args` when the run needs them, and give the gate the same flags. `--args` splits on commas, so a reason that holds a comma needs gcloud's delimiter form, which names another separator between carets, and a reason with a space needs the whole flag quoted:

```sh
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" --wait \
  "--args=^;^admin;backfill-cited-frames;--ai-bucket=$AI_BUCKET;--conversation-export=$NAME;--sha256=$SHA256;--accept=spec_a@cv_b=rebuilt by route 8, owner approved"
```


```sh
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=admin,backfill-cited-frames,--ai-bucket=$AI_BUCKET,--conversation-export=$NAME,--sha256=$SHA256
```

The apis release deploys before the first pass, and then the first of production's two edits of `v2_settings` applies ([The identity version 2 setting](#the-identity-version-2-setting)). Rows stored in another form ([Definition rows stored in another form](#definition-rows-stored-in-another-form)) exist only in a store that was served, with identity version 2 on and route 4 mounted, by a revision older than the one that stores the canonical form by construction. Production's store has never been served that way, so in the production cutover the repair is its dry run alone, read as proof: its `datasets_definition_rows_repaired` line must read `rewritten` 0 and `deleted` 0. A `rewritten` or `deleted` count above 0 stops the cutover: the operator leaves `DFO_V2_DEFINITION_ROWS`, `DFO_V2_IDENTITY`, and `DFO_V2_LIVE_SLOT_PASS` off, takes the counts to the apis service owner, and makes no real run that day. A later real run follows that section, with its dry run and its `deleted` count read first. Until the real run, a dataset that only a saved link names answers `404 dataset_unknown`, as that section states. The dry run comes once, after traffic has moved and the previous revision has finished its requests. The worker needs no wait, since builds write no definition row: `promote_definition` in `src/dfo_apis/v2/builds.py` reads the row and writes the registry and the dataset row, and only route 4 (`naming.write_named`), Search's definition writer and the repair write `datasets.memo` definition rows. Before the release deploys, record the revisions serving:

```sh
PREVIOUS_APIS_REVISION=$(gcloud run services describe "$SERVICE_APIS" --region="$REGION" --project="$PROJECT_ID" --format=json |
  python3 -c 'import json, sys; print(" ".join(t.get("revisionName", "-") for t in json.load(sys.stdin)["status"]["traffic"] if t.get("percent", 0) > 0))')
echo "$PREVIOUS_APIS_REVISION"
```

It must print one revision name. After the deploy, the block below stops while that revision still takes traffic. Otherwise it reads that revision's request timeout, `spec.timeoutSeconds`, which differs by environment, waits that long plus Cloud Run's 10 seconds of shutdown grace, and runs the dry run:

```sh
SERVING_REVISIONS=$(gcloud run services describe "$SERVICE_APIS" --region="$REGION" --project="$PROJECT_ID" --format=json |
  python3 -c 'import json, sys; print(" ".join(t.get("revisionName", "-") for t in json.load(sys.stdin)["status"]["traffic"] if t.get("percent", 0) > 0))')
REQUEST_TIMEOUT=$(gcloud run revisions describe "${PREVIOUS_APIS_REVISION:-unset}" --region="$REGION" --project="$PROJECT_ID" \
  --format='value(spec.timeoutSeconds)')
case " $SERVING_REVISIONS " in
  *" $PREVIOUS_APIS_REVISION "*) STILL_SERVING=yes ;;
  *) STILL_SERVING=no ;;
esac
if [ -n "$SERVING_REVISIONS" ] && [ -n "$REQUEST_TIMEOUT" ] && [ "$STILL_SERVING" = no ]; then
  echo "waiting $((REQUEST_TIMEOUT + 10)) seconds for $PREVIOUS_APIS_REVISION to finish its requests" &&
  sleep $((REQUEST_TIMEOUT + 10)) &&
  gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
    --wait --args=admin,repair-definition-rows,--dry-run
else
  echo "stop: serving [$SERVING_REVISIONS], previous [$PREVIOUS_APIS_REVISION], timeout [$REQUEST_TIMEOUT]" >&2
fi
```

Once the dry run reads 0 and 0, turn `DFO_V2_DEFINITION_ROWS`, `DFO_V2_IDENTITY`, and `DFO_V2_LIVE_SLOT_PASS` on in one edit, as [The identity version 2 setting](#the-identity-version-2-setting) gives, before the first pass. They then need no apply while Studio is closed, and the backfill and the gate judge the live shares as they will be served. From then on `/v2` answers questions and stores datasets for every caller, under its usual limits.

In each environment the origin catalogue job reads the graph service that environment's search reads (`datasets_graph_base_url` and `search_graph_base` name one service in dfo-infra's apis stack), and a full build slows every search while it runs. Cloud Scheduler starts the scheduled job every 15 minutes through the trigger `$JOB_ORIGIN_CATALOGUE-tick` (`origin_catalogue.tf` in dfo-infra's apis stack). A new ISO week, an ingestion and a new image each give the job a new build identity ([Identity and skip](origin-catalogue.md#identity-and-skip)), so the first tick after any of them starts a full build. So pause the trigger before the first pass and keep it paused until `ai` reopens. A pause stops new executions and leaves a running one alone. The alert in `origin_catalogue.tf` on no run completing can fire while the trigger is paused. The `describe` below must print `PAUSED`:

```sh
: "${JOB_ORIGIN_CATALOGUE:?set JOB_ORIGIN_CATALOGUE to the scheduled origin catalogue job}" "${SERVICE_APIS:?set SERVICE_APIS to the apis service}"
gcloud scheduler jobs pause "$JOB_ORIGIN_CATALOGUE-tick" --location="$REGION" --project="$PROJECT_ID"
gcloud scheduler jobs describe "$JOB_ORIGIN_CATALOGUE-tick" --location="$REGION" --project="$PROJECT_ID" --format='value(state)'
```

Then wait until no execution of the job is unfinished. The first listing below prints each running execution. The second prints each execution with no completion time, which includes one that has not started and so has no `runningCount`. Repeat both until they print nothing. A full build can run for the job's 7200-second task timeout.

```sh
gcloud run jobs executions list --job="$JOB_ORIGIN_CATALOGUE" --region="$REGION" --project="$PROJECT_ID" \
  --filter='status.runningCount>0' --format='value(name,status.startTime)'
gcloud run jobs executions list --job="$JOB_ORIGIN_CATALOGUE" --region="$REGION" --project="$PROJECT_ID" \
  --limit=100 --format='value(name,status.completionTime)' | awk -F'\t' '$2 == ""'
```

Then prove that `current.json` names the build the released image's job would make now. The deploy moves the scheduled job to the apis service's image after traffic moves, so the block first checks that the job runs the image the apis service serves. It reads that image with `.github/scripts/serving_image.sh`, the image of every revision `status.traffic` gives more than 0 percent, which exits 3 when those revisions run different images, and compares the job's image with it as `deploy_decide.sh` does. Run the block from a checkout of this repository. It then runs the job once and waits for the execution to end. A run whose identity `current.json` already holds logs `origin_catalogue_job_noop`, a run that builds logs `origin_catalogue_job_published` once `current.json` names its build, and a run that retries a carried-forward UN stage and fails logs `origin_catalogue_job_un_retry_failed` with its identity still published. Each of the three lines carries the run's `identity`, the hash the job computes over its inputs, its own code and the ISO week included. The block then reads the `current.json` of every format root, `format-<N>/` in the job's bucket `$JOB_ORIGIN_CATALOGUE-$PROJECT_ID` as `origin_catalogue.tf` names it, and passes when one holds that identity. Each image writes only its own format root, and the identity hashes the format version, so only the root of the job's own image can hold it, whether that image's format is the newest or, after a rollback, an older one. A run that skips (`origin_catalogue_job_skipped`, for a held ingestion lock, a held lease or an import that did not succeed), refuses (`origin_catalogue_job_refused`) or fails (`origin_catalogue_job_failed`) writes none of the three lines. The block reads what was published, so it stops on any of them whatever the execution's exit status.

```sh
CATALOGUE_RUN=
SERVING_APIS=$(SERVICE="$SERVICE_APIS" REGION="$REGION" PROJECT_ID="$PROJECT_ID" .github/scripts/serving_image.sh)
CATALOGUE_IMAGE=$(gcloud run jobs describe "$JOB_ORIGIN_CATALOGUE" --region="$REGION" --project="$PROJECT_ID" \
  --format='value(spec.template.spec.template.spec.containers[0].image)')
if [ -n "$SERVING_APIS" ] && [ "$CATALOGUE_IMAGE" = "$SERVING_APIS" ]; then
  CATALOGUE_RUN=$(gcloud run jobs execute "$JOB_ORIGIN_CATALOGUE" --region="$REGION" --project="$PROJECT_ID" \
    --async --format='value(metadata.name)')
fi
if [ -n "$CATALOGUE_RUN" ]; then
  until [ -n "$(gcloud run jobs executions describe "$CATALOGUE_RUN" --region="$REGION" --project="$PROJECT_ID" \
    --format='value(status.completionTime)')" ]; do sleep 30; done
  BUILT=
  for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
    BUILT=$(gcloud logging read "labels.\"run.googleapis.com/execution_name\"=\"$CATALOGUE_RUN\" AND jsonPayload.event=(\"origin_catalogue_job_noop\" OR \"origin_catalogue_job_published\" OR \"origin_catalogue_job_un_retry_failed\")" \
      --project="$PROJECT_ID" --freshness=1d --format='value(jsonPayload.identity)')
    [ -n "$BUILT" ] && break
    sleep 10
  done
  POINTERS=$(gcloud storage ls "gs://$JOB_ORIGIN_CATALOGUE-$PROJECT_ID/format-*/current.json")
  POINTER=
  while read -r CANDIDATE; do
    [ -n "$BUILT" ] && [ -n "$CANDIDATE" ] || continue
    HELD=$(gcloud storage cat "$CANDIDATE" </dev/null | python3 -c 'import json, sys; print(json.load(sys.stdin).get("identity", ""))')
    [ "$HELD" = "$BUILT" ] && POINTER=$CANDIDATE
  done <<< "$POINTERS"
  if [ -n "$POINTER" ]; then
    echo "published: $POINTER holds identity $BUILT, which $CATALOGUE_RUN computed"
  else
    echo "stop: $CATALOGUE_RUN logged identity [$BUILT], and no format root holds it" >&2
  fi
else
  echo "stop: the job runs $CATALOGUE_IMAGE and $SERVICE_APIS serves [$SERVING_APIS], or the execution did not start" >&2
fi
```

On `stop`, read the execution's `origin_catalogue_job_skipped`, `origin_catalogue_job_refused` or `origin_catalogue_job_failed` line, its `origin_catalogue_job_discarded` line, written when the ingestion lock was taken or the import key moved while it built, or its `origin_catalogue_job_lost_publish_race` line, written when another run moved `current.json` first. Settle its cause, wait until both listings print nothing, and run the block again with the trigger still paused. Each reopen of `ai` below resumes the trigger. When the cutover stops before the close, resume it with the same `resume` command.

Run the first pass with `ai` open: `export_pass`, then the backfill. Settle what it reports before the window, since the second pass meets the same pairs, and keep its object name as `FIRST_NAME="$NAME"`. Then merge `ai`'s release to `main` and let CI finish. `deploy-prod.yml` calls `build-deploy.yml`, whose deploy job runs in the `production` GitHub Environment, and a required reviewer on that Environment holds the job until someone approves it; confirm in the Environment's settings that it has one before the merge. That approval is the only hold: approve the deploy only after the cited-frames gate exits 0. Then close `ai`. Its service is public (`allow_unauthenticated = true` in dfo-infra's `ai` stack), and no other principal holds `roles/run.invoker` on it: the website reaches Studio and the `/mcp` mounts through the public URL with a bearer token. Removing `allUsers` refuses every request with 403. The removal takes about two minutes to reach every front end (dfo-infra's prod apis README), and one 403 shows only that the front end which answered has it. So the block probes the public URL every 10 seconds and notes the time only once 300 seconds have passed since the removal and every probe of the last 120 seconds answered 403. It then waits 960 seconds: a request already running can last the service's 900-second timeout, Cloud Run gives an instance 10 seconds of shutdown grace after it, and the rest is margin.

```sh
gcloud run services remove-iam-policy-binding "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
  --member=allUsers --role=roles/run.invoker &&
REMOVED=$(date +%s) && LAST_OPEN=$REMOVED &&
until [ $(( $(date +%s) - REMOVED )) -ge 300 ] && [ $(( $(date +%s) - LAST_OPEN )) -ge 120 ]; do
  [ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/status/telemetry")" = 403 ] || LAST_OPEN=$(date +%s)
  sleep 10
done &&
CLOSED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ) &&
sleep 960
```

Then check that no conversation holds a live lease. The plan rewrite job's `--count` mode reads every conversation read-only and writes nothing. Run it on the image the service serves, and read `busy` from its `plan_rewrite_summary` line, which counts the conversations whose lease is live; it must read 0. Its exit status also counts other reasons, so `execute` can report a failure while `busy` reads 0, and an empty read means the line has not reached Cloud Logging yet: read again. The count is a second check after the drain: a lease lapses 45 seconds after its last renewal, so `busy` at 0 does not on its own prove that no stream runs.

```sh
SERVING_IMAGE=$(gcloud run services describe "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
  --format='value(spec.template.spec.containers[0].image)')
gcloud run jobs update "$SERVICE_AI-plan-rewrite" --image="$SERVING_IMAGE" --region="$REGION" --project="$PROJECT_ID"
START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
gcloud run jobs execute "$SERVICE_AI-plan-rewrite" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=-m,harness.db.plan_rewrite,--count
gcloud logging read "resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"$SERVICE_AI-plan-rewrite\" AND timestamp>=\"$START\" AND jsonPayload.event=\"plan_rewrite_summary\"" \
  --project="$PROJECT_ID" --format='value(jsonPayload.busy)'
```

The plan rewrite's dry run and `--apply`, the price key rewrite, the legacy plan retire and the conversion restore's `--apply` write conversations, and none of them runs from the close until the gate exits 0.

Then run the second pass: `export_pass`, then the block below. It runs the backfill and then the gate on the new export, with any `--accept` and `--accept-shortfall` flags on both, only when the export is not the first pass's and its header's `generated_at` is later than `CLOSED_AT`. Otherwise it stops: the frames cited between the two exports would be missing.

```sh
GENERATED_AT=$(gcloud storage cat "$EXPORT" | head -1 | python3 -c 'import json, sys; print(json.load(sys.stdin)["generated_at"])')
if [ "$NAME" != "${FIRST_NAME:?set FIRST_NAME to the first pass export}" ] && [[ "$GENERATED_AT" > "${CLOSED_AT:?}" ]]; then
  gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
    --wait --args=admin,backfill-cited-frames,--ai-bucket=$AI_BUCKET,--conversation-export=$NAME,--sha256=$SHA256 &&
  gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
    --wait --args=admin,cited-frames-gate,--ai-bucket=$AI_BUCKET,--conversation-export=$NAME,--sha256=$SHA256
else
  echo "stop: the second export is not new ($NAME, generated $GENERATED_AT, closed $CLOSED_AT)" >&2
fi
```

When the gate fails on pairs that cannot be settled within the window, reopen `ai` on the release it serves with the reopen block below, reject the pending deploy, and deploy nothing. `ai` then serves as it did before the close, and nothing is lost. Both passes' backfill writes stay: kept versions with their `hold` rows and `pinned_version_map` rows, imported versions with their file jobs, and the objects it staged. From the first backfill without `--dry-run`, the store holds `datasets.v2_version` rows, so the [compatibility check](#compatibility-check) refuses every apis rollback to an image without the v2 migrations with `v2_versions_present`. Settle the failing pairs with `ai` open, then restart the cutover at the pause of the origin catalogue trigger, since the reopen resumed it, with a fresh export. `ai`'s release is already on `main` at the restart, so in place of the merge, rerun the rejected run with `gh run rerun RUN_ID --repo DevelopmentFinanceObservatory/ai`, `RUN_ID` being that run's id. Its deploy job waits for approval again. If the rerun brings back no deploy job waiting for approval, dispatch the workflow on `main` with `gh workflow run deploy-prod.yml --repo DevelopmentFinanceObservatory/ai --ref main`. The dispatch deploys the head of `main`, so check first that it is still the release commit. It runs CI, and the `production` Environment's reviewer then holds its deploy job.

Once the gate exits 0, and with `ai` still closed, run `identity_setting` ([The identity version 2 setting](#the-identity-version-2-setting)) once more: all three lines must end in `DFO_V2_IDENTITY=true DFO_V2_LIVE_SLOT_PASS=true`, since a new Studio card needs `POST /v2/datasets`, and the gate passed the live shares for the holds that the second setting keeps. Then approve the pending deploy, in the `main` run of `deploy-prod.yml`. Its `build-deploy.yml` job, with the input `environment` set to `production`, builds and pushes `REGION-docker.pkg.dev/PROJECT_ID/AR_REPO/dfo-ai:<commit>`, moves the service with `gcloud run services update "$SERVICE_AI" --image=IMAGE --region=REGION --project=PROJECT_ID`, which leaves IAM alone, and points the Langfuse export job at the image where the environment sets `JOB_LANGFUSE_EXPORT`. It calls no route of the service, so it deploys while `ai` is closed. The new revision applies the harness's migrations at startup. Before the reopen, check with your own identity token that the new revision is ready and serves all traffic, and that the app answers. Cloud Run's front end answers `/healthz` itself, so the request goes to `/status/telemetry`, which reaches the app:

```sh
gcloud run services describe "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
  --format='value(status.latestCreatedRevisionName,status.latestReadyRevisionName,status.traffic[0].revisionName,status.traffic[0].percent)'
curl -fsS -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$URL/status/telemetry"
```

The three revision names must match and the percent must read 100, and `curl` must print a `telemetry` value. When the deploy stops before it moves the service, or the new revision never becomes ready, keep `ai` closed: traffic stays on the previous image. `DFO_V2_IDENTITY` stays on for a reopen on that image. The startup of a revision that never became ready may already have applied the harness migrations; its log shows a `schema: applied NAME` line for each. Once `0008_conversation_last_write_xid.sql` is applied, its triggers record each write after a conversation's `/v2` conversion, which is how `conversion_restore` leaves a conversation written since. So restore first, from the new revision's image by digest. That revision is the service's latest created revision, `status.latestCreatedRevisionName`; the latest ready one is the previous image. Read its digest before anything redeploys the previous image, which would create a newer revision. Its dry run, the job's default, counts in its `conversion_restore_summary` line, under `outcomes`, the conversations it would put back as `restored`. A revision that took no traffic converted little or nothing, since a conversation converts only when it is loaded. `gcloud run jobs execute --wait` exits 1 for every failure, so `run_restore` below reads the exit status from the execution's task, as `.github/scripts/deploy_compatibility.sh` does. It runs one execution of the restore job with the arguments it is given, waits for it to end, and prints the execution's name and exit status. The tool exits 0 when nothing is left, 1 when a conversation errs or the database refuses, and 3 when only busy conversations remain, or when a trigger verb's table lock is not granted. The block ends with the dry run:

```sh
run_restore() {
  RUN=$(gcloud run jobs execute "$SERVICE_AI-conversion-restore" --region="$REGION" --project="$PROJECT_ID" \
    --async --format='value(metadata.name)' "$@") && [ -n "$RUN" ] || { echo "the execution did not start" >&2; return 1; }
  until [ -n "$(gcloud run jobs executions describe "$RUN" --region="$REGION" --project="$PROJECT_ID" \
    --format='value(status.completionTime)')" ]; do sleep 10; done
  if [ "$(gcloud run jobs executions describe "$RUN" --region="$REGION" --project="$PROJECT_ID" \
    --format='value(status.succeededCount)')" = 1 ]; then CODE=0
  else
    CODE=$(gcloud run jobs executions tasks list --execution="$RUN" --region="$REGION" --project="$PROJECT_ID" \
      --format='value(status.lastAttemptResult.exitCode)')
  fi
  echo "$RUN exit ${CODE:-unknown}"
}
NEW_REVISION=$(gcloud run services describe "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" --format='value(status.latestCreatedRevisionName)')
NEW_DIGEST=$(gcloud run revisions describe "$NEW_REVISION" --region="$REGION" --project="$PROJECT_ID" --format='value(status.imageDigest)')
gcloud run jobs update "$SERVICE_AI-conversion-restore" --image="$NEW_DIGEST" --region="$REGION" --project="$PROJECT_ID"
run_restore
```

When the dry run's `restored` count is above zero, apply the restore. Run it again while it prints exit 3. Exit 1 stops the rollback until the execution's summary line is read:

```sh
run_restore --args=-m,harness.db.conversion_restore,--apply
```

Then drop the triggers, which deadlock the previous image's turn writes, and only then reopen on the previous image with the reopen block below. dfo-ai's `deploy/README.md` gives the drop's steps in "Rolling back from `/v2`", under "Rollback". Its drop refuses while any conversation can still be restored, and its restore refuses once the triggers are gone. Otherwise reopen `ai`, set `datasets_backfill_reads_ai_frames` back to `false`, and write [the files with the names](#files-with-the-names), which the website's switches wait for. Every reopen, after the gate passes or on an abort, runs this block, which also resumes the origin catalogue trigger. The `describe` must print `ENABLED`:

```sh
gcloud run services add-iam-policy-binding "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
  --member=allUsers --role=roles/run.invoker
gcloud scheduler jobs resume "$JOB_ORIGIN_CATALOGUE-tick" --location="$REGION" --project="$PROJECT_ID"
gcloud scheduler jobs describe "$JOB_ORIGIN_CATALOGUE-tick" --location="$REGION" --project="$PROJECT_ID" --format='value(state)'
```

A rollback after the `/v2` revision has served uses the jobs of dfo-ai's "Rolling back from `/v2`" in the order below. Studio is closed first, and it opens again only once the conversations are restored and the triggers are gone. A turn written before the restore, on either image, leaves its conversation `written_since`, which no command restores, and the triggers can deadlock the previous image's turn writes. Every job runs on the `/v2` image by digest, since the previous image has no `harness.db.conversion_restore`. Studio stays closed for at least 21 minutes, and for the two jobs and the move of the image besides. Rehearse the steps in the v2 project before production needs them.

1. Record the `/v2` image's digest, as `NEW_REVISION` and `NEW_DIGEST` above, while its revision is still the latest created, since serving the previous image creates a newer one.
1. Turn off the six website switches that "Going back from v2" in dfo-website's `docs/development.md` names. The website's image and its other v2 switches stay.
1. Leave the apis image, `DFO_V2_IDENTITY` and the other v2 settings as they are. The previous `ai` image and the website's `/api` pages search and build at version 1. The website still reads component pages, their files and the citation links on `/v2`, and `ai`'s conversations cite versions stored there.
1. Close `ai` with the block above that removes `allUsers`. Its last wait of 960 seconds lets every request that was running end, so none still writes a conversation. Until the reopen, apply no change to dfo-infra's `ai` stack, since an apply puts the `allUsers` grant back and opens Studio.
1. Point `"$SERVICE_AI-conversion-restore"` at the `/v2` image and read its dry run, then restore, with `run_restore` from the restore block above, which prints each execution's exit status. Run the `--apply` again while it prints exit 3, which means only busy conversations remain. Exit 0 means nothing is left, and exit 1 stops the rollback until the execution's summary line is read. The `/v2` image still holds the traffic here, so the rollback can also be given up: reopen `ai` on it and turn the website's switches back on. It converts each restored conversation again when it is opened:

   ```sh
   gcloud run jobs update "$SERVICE_AI-conversion-restore" --image="$NEW_DIGEST" --region="$REGION" --project="$PROJECT_ID"
   run_restore
   run_restore --args=-m,harness.db.conversion_restore,--apply
   ```

1. Drop the triggers, dry run first. The drop refuses with exit 1 while any conversation can still be restored, and the restore refuses once the triggers are gone, so it comes second. Run a verb again while it prints exit 3, which means its table lock was not granted:

   ```sh
   run_restore --args=-m,harness.db.conversion_restore,--drop-triggers
   run_restore --args=-m,harness.db.conversion_restore,--drop-triggers,--apply
   ```

1. Once the drop's `--apply` has printed exit 0, serve the previous image by digest, `PREVIOUS_IMAGE` from `gcloud run revisions list`. Where traffic is pinned to a revision, send it to the new one with `update-traffic --to-latest`:

   ```sh
   gcloud run services update "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
     --image="${PREVIOUS_IMAGE:?set PREVIOUS_IMAGE to the image of the previous revision, named by digest}"
   ```

1. Check with the `describe` command above that the new revision is ready and holds all traffic, then delete each revision created since the turn-on whose image digest differs from `PREVIOUS_IMAGE`'s. A revision at 0% traffic still serves a client whose session cookie routes there, and its turns would convert conversations again. Cloud Run refuses to delete the latest revision, which is the previous image's. Set `REVISION_TO_DELETE` to each such revision in turn. `V2_REVISION`, from the first cutover block, names a revision in the v2 project:

   ```sh
   gcloud run revisions delete "${REVISION_TO_DELETE:?set REVISION_TO_DELETE to a revision created since the turn-on}" \
     --region="$REGION" --project="$PROJECT_ID" --quiet && unset REVISION_TO_DELETE
   ```

1. Check with the `curl` command above that the app answers, then reopen `ai` with the reopen block above.

Before rolling forward again, close `ai` as in the cutover above. Then put the triggers back with the same job on the `/v2` image, `--args=-m,harness.db.conversion_restore,--create-triggers` and then the same with `--apply`, since a start of the `/v2` image does not recreate them. Then deploy the `/v2` release as in the cutover, with `DFO_V2_IDENTITY` still on, and turn the website's six switches on last, after [the files with the names](#files-with-the-names). A conversation's before-images are released with the plan-rewrite job's `--release-backup`, which refuses until seven days after its conversion. Never run `plan_rewrite --drop-backup` from the previous image, which drops every before-image with no check. The plan-rewrite job runs from the `/v2` image. dfo-ai's `deploy/README.md` gives the rest under "Rolling back from `/v2`" and "Conversion restore".

#### Find a holder from its digest

The gate, the backfill and the other jobs name a holder by its kind and the start of the SHA-256 of its id, since anyone who has a share's or a component's id can open it. A component's, a page's or a pin's digest has 16 hex digits. A share's has 4, because its id is short enough to hash every one and the share route is public: about 3.3 billion possible ids fit each digest, too many to request one by one. `admin takedown`, `admin withdraw` and `take-down-share` print the ids themselves, because the operator acts on them. `pin:cited-frames` is a constant and is printed as it is. No repair needs the id: `admin backfill-cited-frames` finds the holders itself and places the holds a `kept_unheld` pair lacks. To look at one holder, put the digest in the query for its kind. The query prints the id to that terminal, so paste its output nowhere.

```sql
-- "share digest DIGEST slot N", in the presentation database: each share the digest fits, with
-- the card and the frame of its slot N and the frame its last check serves. For a line of
-- `admin map-components` whose `mode` is `live` or `snapshot`, N is its `slot`, or 1 without one.
SELECT s.id, s.kind, s.created_at, s.deleted_at, card.component_id,
       card.frame_spec_id, card.frame_content_version,
       served.frame_spec_id AS served_spec_id, served.frame_content_version AS served_version
FROM presentation.share s
LEFT JOIN LATERAL (
    SELECT * FROM presentation.share_slot
    WHERE share_id = s.id AND slot = N ORDER BY revision DESC LIMIT 1
) card ON true
LEFT JOIN presentation.share_slot_check served
    ON served.share_id = s.id AND served.slot = N
    AND served.component_id = card.component_id
    AND served.component_revision = card.component_revision
WHERE left(encode(sha256(convert_to(s.id, 'UTF8')), 'hex'), 4) = 'DIGEST';

-- "component digest DIGEST", "component_digest=DIGEST", "page_digest=DIGEST", or a line of
-- `admin map-components` whose `mode` is `card`, in the presentation database: a `cmp_` id, or
-- the `comp_` id of a component or a page
SELECT component_id FROM presentation.component
WHERE encode(sha256(convert_to(component_id, 'UTF8')), 'hex') LIKE 'DIGEST%'
UNION ALL
SELECT id FROM presentation.v2_component
WHERE encode(sha256(convert_to(id, 'UTF8')), 'hex') LIKE 'DIGEST%';

-- "composition DIGEST", in the presentation database
SELECT composition_id FROM presentation.composition
WHERE encode(sha256(convert_to(composition_id, 'UTF8')), 'hex') LIKE 'DIGEST%';

-- "pin digest DIGEST", in the datasets database
SELECT DISTINCT principal FROM datasets.artifact_reference
WHERE encode(sha256(convert_to(principal, 'UTF8')), 'hex') LIKE 'DIGEST%';
```

Among 10,000 stored shares, a digest fits the right one and, about one time in seven, another. When several come back, the share meant is the one whose slot N has the line's pair, as its card's frame or as the frame it serves. If the line has no pair, compare its component digest (`card_digest` on a line of `admin map-components`) with the digest of `component_id`, and drop a share created after the line's time or deleted before it. A `component_mapping_deferred` or `component_mapping_failed` line gives the kind of its digest as `kind=share` or `kind=component`. If two shares still fit, treat the line as naming both.

### Map old cards and shares to components

`admin map-components` gives each v1 card (`cmp_`), card share and canvas share its `/v2` component. An old link keeps its v1 page until its id is mapped. While `DFO_V2_MOUNT_COMPONENTS` is on for the maintenance job, `recover` also maps, for up to 120 seconds of new ids a run, and goes on from there at the next run.

Do these steps in this order in every environment that keeps its data:

1. Deploy an image that has migration `1009_component_intent_fill.sql`, before `DFO_V2_MOUNT_COMPONENTS` is on for the maintenance job and before anyone runs the map by hand. An earlier image maps cards without `select.intent`. The website draws a table or key number from the intent, and moves an old link to its component page only when every item has rows and an intent.
1. Run `admin load-id-map`, `admin migrate-pins` and `admin backfill-cited-frames`. A share that refreshed onto a frame built by v1 has no `/v2` version until the back-fill writes one, and is deferred as `frame_unmapped` before that.
1. Run the dry run and read its counts.

   ```sh
   gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
     --wait --args=admin,map-components,--drain,--dry-run
   ```

1. Run the same command without `--dry-run`. A second run maps only what changed in v1 since, and tries the deferred ids again.
1. Before old links move to their component pages, and before component pages can be edited, look in the output for `slot_not_shown` with `result` `unchanged`. Each is a page that an earlier image mapped, with rows its share never showed. Withdraw it with `admin withdraw`, or its link moves to those rows once its cards have their intents. The withdrawal also deletes the v1 share, so its old link stops opening. A page that its owner has edited on `/v2` leaves this list.

The map draws each line, bar, table and key number on `/v2` before it writes, and compares the values, periods, labels, units and order with v1's drawing: the stored one on the card's own frame, and v1's render on any other frame a share shows. A label or unit that v1 stored as a bare graph id may read as the graph's name of that id. Series ids and source keys are internal and are not compared, and neither is a setting that only the `/v2` drawing records. A unit or a point that gains a member is a difference.

A card gets its intent only once it draws alike on every frame it is shown on: its own, and each one that a share shows it on. A difference on one share's frame therefore defers the card and every share of it. When one of those frames has expired or was withdrawn, the drawing there cannot be compared, so the card maps without an intent.

The sources and warnings of the two drawings are compared as well. A difference there is counted and does not defer the card, since `/v2` may state more about the data than v1 did.

A card mapped by an earlier image gets its intent from the same command, in the revisions it already has, after the same check. Its live drawing stays on the version it last refreshed to. A live slot that has refreshed since the earlier image mapped it gets no intent once the frame it was mapped on expires: every run lists it as `unchanged` with `frame_gone`, and its link stays on the v1 page.

A mapped live card follows v1's rules on a later version until its selection or source is edited. When a listed country is missing there, a card that listed every country of the version it was made on draws every country the later one has, and any other card draws the listed ones that are left. To tell the two apart, the drawing reads the version the card was made on, which the mapped card keeps. If that version was withdrawn, has expired or has lost its file, the card stays on the version it draws, with `drawn_on.fallback.reason` `value_unmatched`, and the refresh writes a `component_pass` warning with `original=` and the version. A card that already stands on a version without a listed country stays readable, and draws the listed countries that are left. A page read decodes each such version once, however many of its cards were made on it. A page whose cards need many large versions can pass the read's 30-second limit and answer 503: 24 cards made on 24 versions of 250,000 rows take about 48 seconds of CPU.

A share's page on the website empties a slot that no card it shows names, as `shareForViewer` in the website's `src/lib/chat/sharePrune.ts` decides from the share's payload. `share_slots.py` holds the same rule, and `tests/apis/presentation/components/share_slots.json` holds the cases for both. A share with such a slot in any of its revisions is deferred before its page is written. A payload that lists no cards hides none, and a deleted share still maps, since its component page is not published.

A share's page takes the arrangement that the share saved as its `layout`, when the layout can state the arrangement exactly: `share_layout.py` holds the rule, which gives what the website's `pageLayoutOf` gives. Otherwise the page maps without a layout, and the website keeps the share's link on its v1 page. The layout is stored when the share is mapped, so a page mapped earlier has one only once its share changes.

A deferred id is unchanged: its link opens on its v1 page with the numbers it showed before. A share mapped earlier can be deferred for a later revision. Its component page then gains nothing from that revision, and a card its owner took off is still withdrawn from it. So is a card that another one replaced in its slot, and the slot gets a component of its own again once the share maps. A mapped card that cannot take an intent keeps its component, and its link stays on the v1 page as well. Each later run lists it as `unchanged` until the frame is back. The command exits 1 while any id is deferred. It writes these lines, in a dry run too, where nothing is stored and `--owner-export` is not applied:

- One `legacy_component_stays_on_v1` warning for each id that stays, and for each mapped share with `slot_not_shown`, with `digest`, `kind`, `mode` (`live`, `snapshot`, or `card` for a card itself), `result`, `code` and `detail`. A share's line also gives its first `slot` that shows a card and that card's `card_digest`.
- One `legacy_component_states_differently` line for each mapped id whose sources or warnings differ, with the same `digest`, `kind`, `mode`, `slot` and `card_digest`, and `differences` (`sources_differ`, `warnings_differ`).
- One `legacy_component_without_layout` warning for each share whose saved arrangement gives its page no layout, with the same `digest`, `kind`, `mode`, `slot` and `card_digest`, and the reason as `layout`.
- One `legacy_component_mapping` line for each batch, with `mapped`, `deferred`, and `ids_left`, which is true while later ids remain. An `unchanged` id is in neither count.
- One `legacy_component_mapping_counts` line at the end, which counts the ids by `result`, `code`, `kind` and `mode`. `result` is `mapped`, `repaired` (given the intent it lacked), `unchanged` (mapped earlier, and still without one) or `deferred`. Its `stated_differences` counts the ids whose sources or warnings differ by `difference`, `kind` and `mode`. Its `layouts` counts the mapped shares by `layout`, `kind` and `mode`, where `stored` is a page that got its layout.

| `code` | Why the id stays on v1 | What to do |
| --- | --- | --- |
| `frame_unmapped` | A frame it shows has no `/v2` version | Run `admin backfill-cited-frames`, then the map |
| `labels_unread`, `frame_unread` | The graph or the frame store did not answer | Run the map again |
| `keep_unfinished`, `changed_during_map` | Its version was not yet kept, or the card changed during the run | Run the map again |
| `values_differ`, `periods_differ`, `labels_differ`, `units_differ`, `order_differs`, `settings_differ` | `/v2` draws it differently. `detail` names the card by its component digest, and the first difference | Leave it, or fix the cause and run the map again. A name that changed in the graph since the card was made gives `labels_differ`. The title of a table, line, or bar card is compared only when the card's intent holds one: any other title was made up from the data, and `/v2` can word it differently. The title of a key number is always compared, because nothing else in it names the measure |
| `drawing_refused` | `/v2` refuses the selection on this data, or a listed country is missing and the version the card was made on cannot be read, which `detail` names | As above |
| `saved_drawing_unavailable` | V1 cannot draw the card on the frame its share shows | Leave it |
| `intent_unsupported`, `kind_unsupported` | The card stores a field or a type with no `/v2` member | Leave it |
| `too_many_items` | The canvas has more than 24 cards | Leave it |
| `slot_not_shown`, `result` `deferred` | A filled slot of the share is named by no card its page shows, so a component page would publish rows the page never did. `detail` gives the slots | Leave it |
| `slot_not_shown`, `result` `unchanged` | The same, for a share that an earlier image mapped. Its component page is published with those rows, and the map leaves it as it is | Decide whether to withdraw the page with `admin withdraw`, which also ends the share's old link. The code does not change the exit code |
| `version_unavailable` | The version expired or was withdrawn during the run | Run the map again |
| `record_missing` | V1 has no stored revision for it | Leave it |
| `failed` | An unexpected error, with its trace on `component_mapping_failed` | Read the trace |
| `frame_gone`, `result` `mapped` or `unchanged` | The id is mapped, but an item has no rows or no intent on `/v2`, because a frame it is shown on expired or was withdrawn | Nothing. It does not change the exit code |
| `frame_gone`, `result` `deferred` | A share shows a card on a frame that expired or was withdrawn, and the card got its intent before the share was made, so the drawing there was never compared | Leave it. It maps once a rebuild brings the frame back |
| `no_figures` | The id is mapped, but an item is a note or source card, which has no rows | Nothing. It does not change the exit code |

No `layout` reason changes the exit code, and none needs an action:

| `layout` | Why the page has no layout |
| --- | --- |
| `not_saved` | The share has several cards and saved no arrangement |
| `cards_unlike_items` | The share's page shows a card that is no item of the component page, such as a text card |
| `card_not_placed` | A card has no saved size, or no place in the saved lines |
| `item_order` | The cards read in another order than the share's slots, which is the order of the page's items |
| `spare_height_unknown` | The share has a key number and saved no `pads`, so only a browser can tell how much of the card's height is empty |
| `size_unsupported` | A size is no whole number of cells, or is outside the bounds of `ComponentLayoutCardRequest` |

### Files with the names

A build writes four files for a version: the canonical Parquet, the named Parquet (recorded as `data`), the CSV and the codebook. A version kept by `admin migrate-pins` or `admin backfill-cited-frames` has the canonical Parquet and a CSV with empty names, and a version built by an image that writes no named Parquet lacks it too. While a version has no `data`, its `format=json`, `format=parquet` and `format=xlsx` answer `503 service_unavailable` with cause `file_pending`, an xlsx prepared before included. A later build of the same rows leaves the version's files as they are, unless storage has lost one of them, when it replaces them all. `admin write-names` writes `data`, for working and kept copies alike.

At the cutover, run it as a step of its own after `ai` reopens and before the website starts to read v2 versions. The website must not read v2 versions until a run has finished with exit status 0, since the JSON rows it draws from answer `503` until then. In an environment whose website already reads v2 versions, run it straight after the deployment of the first image that writes the named Parquet: until it ends, previews and the Excel and Parquet downloads of the stored versions answer `503`. `ai` and the SDK read a version's canonical Parquet from `files.frame`, which every version lists, and from `files.parquet` where the facts list no `files.frame`. Deploy an `ai` that does so before that first image, because an older one reads `files.parquet` alone and refuses the named file. Run it again after each `admin migrate-pins` or `admin backfill-cited-frames` that writes a version, since both store the canonical Parquet and the CSV only. The service owner approves the run. Run it on the image that serves, with `--dry-run` first:

```sh
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=admin,write-names,--dry-run
```

The dry run reads the canonical Parquet of every unexpired version without `data` and checks its SHA-256. It writes nothing and reads no label from the graph. Then run it without the flag:

```sh
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
  --wait --args=admin,write-names
```

For each version the run writes the named Parquet, the CSV and the codebook with the names the graph gives now, cancels its live xlsx and bundle jobs and queues new ones, which the five-minute `recover` schedule dispatches. It deletes no version and changes no id, row of data, expiry or `hold` row. A block on a version's dataset does not stop it, since the block leaves the stored version served and the run publishes no new rows. The CSV it writes has a new digest, as has the CSV of a build that replaces files storage has lost. A `/v2` file link (`/v2/datasets/{id}/versions/{cv}/data?format=csv`) read before the run finds the new CSV. A v1 file link (`/api/datasets/{id}/{cv}/files/{digest}`) read before the run answers `404 artifact_not_found` for the old CSV, and a new read of `/api/datasets/{id}/{cv}` lists the link that works. A snapshot share of a v2 version stores the old digest for good, so its download needs a website that serves the version's current CSV when no file has the stored digest. Deploy that website before the run wherever such a share exists. A kept version's old CSV, xlsx and bundle stay in the pinned bucket with no row naming them, and the run logs each at `ERROR` as a build's repair does. Each version commits alone, so an execution that is cancelled or reaches the job's timeout is started again with the same command and goes on with the versions that are left.

Each run ends with one `datasets_names_written` line:

- `working` and `kept` count the versions it found without `data`, by the copy their files are read from. A run that finds none reads 0 and 0.
- `written` counts those that have it now, or that a real run would write when `dry_run` is true.
- `withdrawn` and `expired` count versions no route serves. They do not fail the run.
- `unreadable` counts versions whose canonical Parquet is gone, has other bytes than its record or is no canonical frame.
- `names_unread` counts versions whose graph read failed. Only a real run can count one, so a dry run reads 0.
- `changed` counts versions whose files another writer changed while the run wrote its own, such as a build or a file job.
- `failed` counts versions left by any other error.

The command exits 1 with nothing written when it can open no graph release (`graph_release_unavailable`). It exits 1 when `unreadable`, `names_unread`, `changed` or `failed` is above 0, and writes one `datasets_names_unwritten` line for each such version with its `version_id`, `reason` and `detail`. Run it again for `names_unread`, `changed` and `failed`. An `unreadable` version stays so on every run. When its object is gone, a build of the version, such as `POST /v2/datasets/{id}/versions` with the body `{"rebuild": "cv_..."}`, writes all four files, provided the sources still give the same rows. Otherwise take the version to the apis service owner before the website reads v2 versions. That includes a version whose object is there with other bytes than its record, whose files no build replaces, and one that stays `names_unread` on every run because its names take longer than 60 seconds to read. Until the owner settles it, clients keep getting `503 service_unavailable` with a `Retry-After` for its `json`, `parquet` and `xlsx`. The step is done when a run without the flag exits 0.

### The component pass reads labels

The component pass decides whether to switch a saved card from the rows its read will send, so it reads labels from the graph. On a synthetic set of 1,000 cards it sends 92 label lookups to the graph on a cold label cache and none on a warm one, and about 1.6 seconds of processing. One lookup is one or more graph requests, so 92 is a floor on requests; the graph time is the request count times the graph's latency at the time. Each run ends with one `component_pass_report` line that counts each outcome, the cards within a tenth of the 2 MiB bound (`near_bound`), the label reads (`label_reads`, which counts every lookup, those the cache answers included), the confirming reads, the reads that hung (`hung_reads`), and `graph=ok` or `graph=unavailable`.

A label read ends one of three ways. A fault proven to be the card's own (a node the graph omits, a read that does not advance, a read past the byte cap, or a 400, 413 or 422) records the fallback `labels_unreadable` and the job completes. A deadline, a transport error, a failed ID-token mint, or a 401, 403, 408, 429 or 5xx makes the pass ask the graph directly: one small confirming read of our mixer under a 10-second deadline, whose answer is reused for 30 seconds within the run. When the confirming read fails too, the graph is down for the run: the pass logs `graph=unavailable`, holds every remaining card that needs labels without opening its file, and defers its own job, which the recovery cycle dispatches again without counting an attempt. When the confirming read answers, the fault belongs to that card's request or to the UN deployment: the pass holds that one card (`outcome=held reason=label_read_failed`, with "the graph answered the confirming read"), goes on to the next, and ends the attempt with an error. Anything else, a 404 included, holds its card the same way.

A deferred pass repeats until the graph answers or a newer publication replaces its target, so nobody needs to start it again. `component_pass_graph_credential_refused` means the confirming read was refused with a 401 or 403, or no ID token could be minted (`status=mint_failed`); a line that repeats on the next cycle means the credential, and the fix is the credential; a single line can be one failed mint, which the minter remembers for 60 seconds. A label read stops at 40 seconds, so an outage costs at most about 50 seconds a run, or about 80 where the card is a saved v1 card whose frame load waits on the graph first. Cards already switched are skipped on each repeat, so only held cards are drawn.

Three limits, each of which leaves the held cards on the version they draw until the next publication, or an edit of a card on the dataset, queues a new pass. When only the UN deployment is down, the cards that read UN labels are held and the job ends failed after its three attempts, while every other card switches. When our mixer is overloaded, so that the small confirming read answers while label reads time out, the same happens to every card that needs labels: `hung_reads` above zero with `graph=ok` on each attempt means load or a UN deployment that hangs; in the second case only cards with UN labels are held. Under load the pass needs a later publication or a quiet hour. And a run has room for about 150 hung reads of native cards, or about 35 of saved v1 cards, inside the 1,800-second dispatch deadline: after two reads hang in a run, later reads get 10 seconds, so a healthy card whose labels take longer than that is held. Each attempt visits the cards in the same order, so a card behind two that always hang can be held on all three attempts.

Before component writes turn on in an environment, send the confirming read once by hand (`Class`, `->typeOf`, to the mixer) and confirm it answers within a second or two.

Read the `near_bound` count of each run: those cards answer 422 `select_limit_exceeded` if a label later grows past the bound.

### recover and age-operations

A route 8 build runs inline only while its request waits, and a job still running when the wait ends goes to the worker. Keep the five-minute `recover` schedule on wherever `DFO_V2_MOUNT_DATASETS` or `DFO_V2_MOUNT_JOBS` is on, since it is what finds a job whose instance died before the job was handed off or finished.

`recover` runs every five minutes once `datasets_recover_schedule_enabled` is on in `infra`. Turn it on in every environment that mounts `/v2` jobs (`DFO_V2_MOUNT_JOBS`) before they mount: it is the only path that recovers a lost task. It checks each withdrawal with no purge row and writes a `datasets_withdrawals_unpurged` warning naming the versions whose objects are not yet tombstones, until an operator reruns `admin takedown` for each. The line becomes an `ERROR` listing the versions as `overdue` once one was withdrawn more than 24 hours ago. A live object under a version purged in the last 24 hours goes on a `datasets_withdrawn_objects_found` `ERROR` line, and a v1 revocation of a pair kept as a v2 version that has no withdrawal on a `datasets_revoked_pins_unwithdrawn` `ERROR` line; `admin takedown` of the version clears both. A takedown whose components are not all withdrawn goes on a `datasets_takedowns_unfinished` line with the command that finishes it, a warning that becomes an `ERROR` after 24 hours and leaves the exit code alone.

`recover` asks Cloud Tasks about each v2 job left unclaimed for 10 minutes and re-dispatches the job only once its task is gone. A lookup moves only the job's `updated_at`, so the next run starts with the jobs this one did not reach, and the operation deadline keeps counting from the dispatch. A read or a join never looks a task up. The `recover` identity needs `cloudtasks.tasks.get` on both the default and the background queue. A queue that denies a lookup is asked nothing more in that run, goes on a `datasets_task_lookups_denied` `ERROR` line naming it, and fails the run whatever the other lookups answered, so a missing grant fails loudly; until the grant applies, no job waiting in that queue is re-dispatched. Other failed lookups log a warning and leave their jobs for a later run, and fail the run, on a `datasets_task_lookups_failed` `ERROR` line, only when every lookup of the run failed, unless the run made one lookup and it timed out. The two-minute job budget is split into three shares: 40% for lapsed leases and lost creates, 35% for lookups, and 25% for file-job restarts and inserts. No step spends a later step's share, and the time a step leaves passes to the steps after it, so a backlog of failing creates never stops the lookups. Each Cloud Tasks call makes one attempt under its timeout. The first two steps list each queue apart and take their jobs in turn, so a backlog on one queue never hides the other queue's jobs. A queue whose listing fails goes on a `datasets_job_listings_failed` `ERROR` line naming the listing and fails the run, and the other queue's jobs are still recovered. A queue whose create or lookup times out gets no further Cloud Tasks call in that step, so a slow queue never spends the healthy queue's time; its lapsed leases are still settled. A step that reaches the end of its share stops, the run reports `job_recovery_cut_short` and `skipped_file_jobs` on its `datasets_recovered` line, and the next run takes up the rest, starting with the jobs this one did not reach.

A published version's `expires_at` is 30 days after publication, capped at the earliest working-bucket registration of its file names plus the working bucket's 30-day lifecycle less a run's 25-minute deadline, so no version outlives the objects it reads. A recorded name with no registration rolls the publication back, and the build job fails with `internal_error`. An imported version takes the same cap.

`age-operations` runs daily. Beside the operation and memo rows, it deletes the object name registrations (`datasets.version_write`) of every `cv_` with no version row and no withdrawal of it or an input once they are older than the working bucket's 30-day lifecycle and a run's 25-minute deadline, and the registering attempt no longer holds its job's claim. Last, it reads again up to 100 of the lists of places that passed the size cap 30 to 60 days ago (`datasets.capped_place_list`), from `DATASETS_SDMX_BASE_URL` and `UN_GRAPH_BASE_URL`, for ten minutes at most. A list still past the cap renews its row, and one that now fits loses it. A failed read marks its row (`failed_at`), and later runs read marked rows after the others. Three failed reads in a row of one deployment end its part of the run, and none of its rows is deleted that day when an unmarked row gave the last of the three or was left unread. A read that succeeds clears the mark. The run's `datasets_place_lists_rechecked` line is then a `WARNING`, the exit code is unchanged, and the next day's run tries again.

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
| `JOB_DATASETS_REFERENCE_GATE`    | Environment | Variable | Optional. Cloud Run Job that runs `datasets-maintenance reference-gate`, which an `ai` release from before `/v2` executes as its recipe gate when it deploys. The deploy points it at the serving image after traffic moves (`dfo-dev-datasets-reference-gate` in dev). Unset, the deploy leaves the job alone. | dfo-infra's apis output `datasets_reference_gate_job_name` |

Every environment variable lives in both the `dev` and `production` GitHub Environments under the same name. In infra, `just handoff apis` sets every environment variable and secret on `dev`, and `just ENV=dfo-prod handoff apis` sets them on `production`, apart from `JOB_DATASETS_REFERENCE_GATE`, which is set by hand from the Terraform output `datasets_reference_gate_job_name`.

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
- Grants the deployer service account `roles/run.developer`, `roles/artifactregistry.writer`, and `roles/iam.serviceAccountUser`, plus `roles/run.invoker` on the apis service and `roles/iam.serviceAccountOpenIdTokenCreator` on itself for the probe step. `roles/run.developer` on the service covers the tagged deploy and the traffic update. It also grants the project-level custom role `dfoApisDeployerQuiesce`. The deploy uses its `run.executions.get` and `run.tasks.list`, since `gcloud run jobs executions describe` and `executions tasks list` read at the project, where a job-scoped grant does not reach: the compatibility check, the held id check and the search catalogue verify read their executions' task exit codes that way. No deploy step uses its Cloud Scheduler list, pause and enable, its `run.executions.list` or its `cloudsql.instances.get`.

### Application (`apis`)

- Builds, tests, warms ResolveKit SQLite caches, and pushes container images.
- Updates Cloud Run revisions using `gcloud run services update --image=...` after CI checks pass.
- Ships migration DDL under `src/dfo_apis/stores/database/migrations/` and `src/dfo_apis/presentation/store/migrations/`; the deploy workflow drives both migration jobs on every deploy (documented in [deploy/postgres.md](postgres.md)).

### Public v2 links

`DFO_EMIT_V2_PATHS` defaults to false. Enable it after the website serves the v2 Graph and Datasets reads and its documentation reader handles the v2 node response. Set it consistently on the API, worker and any maintenance Job that renders bundles. New source documentation links use the node detail's documentation member. A stored Datasets citation uses v2 version facts only when the exact version is available directly or through a proven pinned alias, and the stored row hashes agree.

Legacy live and saved card/slot downloads, query-bearing dataset reads, bundle reproduction calls, rebuild POST bodies, computed frame links and dimension values keep their existing routes. No proven v2 replacement preserves every option and stored rendition on those paths. Bundles already issued keep their original URLs. The client contract's [retired route table](../contract/client/README.md#retired-website-routes) documents the recovery response for those links.

The deploy's warm probe reads `GET /v2` in place of `/api/skills` whenever the staged revision sets `DFO_V2_MOUNT_SERVICE=true`, and requires a 200 (see the stage list). The Explorer schema and UN-term reads continue to warm their existing responses.
