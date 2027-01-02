# Deployment

GitHub Actions builds the `dfo-apis` image and moves the Cloud Run services and jobs to it. The `infra` repository creates those services and jobs, with their settings, secrets, databases and access.

This page covers deploys, the compatibility check, rollbacks, the maintenance tasks, and secrets and variables. Each part of the platform has its own guide:

- [postgres.md](postgres.md): database connections, roles and migrations.
- [graph.md](graph.md): the Graph surface.
- [graph-release.md](graph-release.md), [origin-catalogue.md](origin-catalogue.md) and [search-catalogue.md](search-catalogue.md): the three files the API serves from, their jobs and alerts.
- [takedown.md](takedown.md), [withdraw.md](withdraw.md) and [purge.md](purge.md): removing a wrong figure, a component, or a cached file.
- [restore.md](restore.md): restoring a database or undoing a recipe migration.

The commands below use the names in [Variables and secrets](#variables-and-secrets) as shell variables, with the values of the environment you work on. Run those that use `.github/scripts` at the root of a checkout of this repository.

## Decisions

- **Terraform ignores the image.** `infra` sets everything else on a service or job, so an apply does not undo a deploy.
- **One set of steps.** Dev, v2 and production run the same `deploy.yml`. They differ in the GitHub Environment that holds their variables.
- **A rollback uses the newest scripts.** It builds the older commit with the workflow and scripts of the branch tip. It applies no migration, so the older code runs on the newer schema.
- **The newest deployed image judges a rollback.** An older image does not know the protections that later ones added. The migration jobs keep the newest image, also after a rollback, and the check runs there.
- **A job writes only the format root of its own image.** Scheduled jobs therefore follow the image that serves. The origin catalogue job moves only after traffic does, and a separate job without a schedule (`JOB_ORIGIN_CATALOGUE_CANDIDATE`) builds for the new image.
- **The new revision is probed before it takes traffic.** Cloud Run gives little CPU to an instance without requests, so the probe also makes it finish what it loads at start.

## How a deploy runs

| Environment  | Workflow          | Starts on                                                                           |
| ------------ | ----------------- | ----------------------------------------------------------------------------------- |
| `dev`        | `deploy-dev.yml`  | A successful CI run on `dev`. It deploys the tip of `dev`, if CI passed on it       |
| `v2`         | `deploy-v2.yml`   | A push to `v2`, once CI passes. A dispatch is for a rollback and needs `target_sha` |
| `production` | `deploy-prod.yml` | A push to `main`. The job waits for an approval                                     |

`dev` and `production` also take a dispatch, which deploys the dispatched commit even when nothing changed. A push deploys nothing when the serving revision was built from the same inputs (`deploy_decide.sh` lists the paths). Runs of one environment queue and do not cancel each other.

The order matters when you deploy by hand:

1. Point the scheduled jobs at the image that serves, in case an earlier run left them elsewhere.
1. Build the image and run the [compatibility check](#compatibility-check).
1. Run the datasets migrations, then the presentation migrations. On dev and production the maintenance job moves next.
1. Check that the origin catalogue, the graph release and the search catalogue load in the new image, and build those that do not.
1. Start the new apis revision without traffic, under the tag `candidate`, and probe it.
1. Move the worker, and on v2 the maintenance job. The worker moves before the apis service, so that no new definition reaches a worker that reads it wrongly.
1. Move traffic, then the scheduled jobs, and check that every source has a family.

### When a deploy stops

Before traffic moves, the previous revision keeps serving, and the run returns the jobs, with their args, and the worker to its image. The migration jobs keep the new image once the check has passed. The next run, or a rerun, starts again from the build. On v2, rerun all jobs, because the run has to check the branch tip again.

After a failure before the move, traffic stays pinned to the serving revision. An `infra` change to the apis service then takes effect only after the next successful deploy.

| The run says                                                                                            | What to do                                                                                                                                                                                                                                                                                                                                                                                           |
| ------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Missing vars.NAME`                                                                                     | Set the variable in the GitHub Environment ([Variables and secrets](#variables-and-secrets)).                                                                                                                                                                                                                                                                                                        |
| `target_sha` is not a full commit, is not on the branch, is not an ancestor, or needs rollback selected | Correct the input. A `target_sha` other than the dispatched commit deploys only as a rollback.                                                                                                                                                                                                                                                                                                       |
| The v2 tip moved while the rollback waited                                                              | [Freeze pushes](#roll-back) and dispatch again.                                                                                                                                                                                                                                                                                                                                                      |
| `rollback_target_layout`                                                                                | [Roll back by hand](#roll-back-a-target-without-dfo_data_tools).                                                                                                                                                                                                                                                                                                                                     |
| The compatibility check stopped the run                                                                 | See [Compatibility check](#compatibility-check).                                                                                                                                                                                                                                                                                                                                                     |
| A migration job failed                                                                                  | Read its log ([Database errors in the logs](#database-errors-in-the-logs)). Migrations only go forward, so fix the file and deploy again.                                                                                                                                                                                                                                                            |
| Warning: `datasets.held_id` has records made under another taxonomy                                     | The deploy goes on and the records still serve. Run the rehearsal again with the new image's taxonomy and load it ([Identity map](#identity-map)).                                                                                                                                                                                                                                                   |
| The alias table is keyed by a name a stored definition contains                                         | Remove each alias row that a `datasets_alias_key_held` line names, and deploy again. A first name never changes, so the two names keep two ids.                                                                                                                                                                                                                                                      |
| The held id check failed or reported no exit code                                                       | Read the error on the execution's `datasets_held_digests_checked` line. Exit 4 means that the store could not be read. Fix the access and run again.                                                                                                                                                                                                                                                 |
| The origin catalogue was not built or verified                                                          | See "Deploys" in [origin-catalogue.md](origin-catalogue.md).                                                                                                                                                                                                                                                                                                                                         |
| The second graph release verify failed                                                                  | See "Deploys" in [graph-release.md](graph-release.md). The message says whether a hold lets the deploy go on.                                                                                                                                                                                                                                                                                        |
| No loadable search catalogue, or `release_mismatch` after two retries                                   | See [search-catalogue.md](search-catalogue.md).                                                                                                                                                                                                                                                                                                                                                      |
| The revision does not run one of the pushed digests                                                     | An `infra` apply ran during the deploy. Wait for it to end and run again.                                                                                                                                                                                                                                                                                                                            |
| The candidate revision answered a probe with an error                                                   | Read the step "Warm the candidate revision". For a route with an error, read the log of that revision. On a 401 or 403, check that the deployer has `roles/run.invoker` on the apis service. When no token was made, check that it has `roles/iam.serviceAccountOpenIdTokenCreator` on itself. Dev moves traffic all the same when the probe was slow or refused and the image does not serve `/v2`. |
| Traffic does not follow the latest revision with the released image                                     | An `infra` apply overlapped the deploy. The run leaves traffic as it found it. Dispatch the deploy again.                                                                                                                                                                                                                                                                                            |
| "Point the scheduled jobs at the staged revision's image" failed                                        | The release serves, but a job runs the old image. Run the same commit again.                                                                                                                                                                                                                                                                                                                         |
| "Check every source has a family" failed                                                                | The release serves, but an answer pinned to the named source is refused. [Extend the taxonomy](#extend-the-identity-taxonomy).                                                                                                                                                                                                                                                                       |
| The run could not return a job, the worker or the `candidate` tag                                       | Run again. If no run can follow, point the job at the serving image with `deploy_reconcile.sh`, as [below](#roll-back-a-target-without-dfo_data_tools).                                                                                                                                                                                                                                              |

If a deploy over an image without the `dfo_data_tools` package loses its runner before traffic moves, the next run returns the graph release job's image without its args. Run the command for it at the end of [Roll back a target without dfo_data_tools](#roll-back-a-target-without-dfo_data_tools).

## Compatibility check

Before a deploy migrates, and three times during a rollback, `verify-compatible` in the newer image asks both stores whether the other image can run beside them (`.github/scripts/deploy_compatibility.sh`). It compares the migrations of the two commits and looks for rows that the older code would show or rewrite wrongly. It writes nothing.

A commit states that it keeps a protection with a line `HONOURS = "<protection>"`. An image that does not state one is refused once the store has a row that needs it. A deploy whose commit drops a protection is refused whatever the stores hold.

When the step stops, run the `gcloud logging read` query it prints, for each store. A `refused` line has a `code`, its `subject` (a migration or a protection) and a `count`. An `unchecked` line has the `error`. A `warning` line on a deploy stops nothing, because the serving image already runs beside those rows.

| Code                                                                                                                                                                                                                                                                                                                                                                                                                    | Class     | What it means                                                                                                                                                                                                                                             | Next action                                                                                                                                                                                                                 |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `v2_jobs_present`, `v2_versions_present`, `v2_definitions_present`, `account_pin_principals`, `dataset_blocks_present`, `answer_shares_present`, `v2_components_present`, `component_writes_present`, `component_subjects_present`, `component_withdrawals_present`                                                                                                                                                     | refused   | The store has v2 rows that an image without the `subject` migration misreads or rewrites                                                                                                                                                                  | Never override. Keep the serving image with its v2 settings on, and [move the readers back](#switch-the-readers-back-to-v1), or pick a target with that migration                                                           |
| `share_withdrawals_present`, `share_revocations_present`, `component_card_withdrawals_present`, `component_card_revocations_present`, `share_input_withdrawals_present`, `share_input_revocations_present`, `computed_address_withdrawals_present`, `computed_address_revocations_present`, `operator_withdrawals_present`, `dataset_blocks_in_api_present`, `api_row_withdrawals_present`, `withheld_contents_present` | refused   | A version, component or dataset was taken down, and the target does not state the `subject` protection, so it would show or build the withdrawn figures again. `withheld_contents_present` also names up to 20 datasets, each with what ends it in `next` | Never override. Keep the serving image and pause component writes, or pick a target that states the protection                                                                                                              |
| `withheld_rows_present`                                                                                                                                                                                                                                                                                                                                                                                                 | refused   | A takedown named wrong source rows and its block stands. The target would build those rows again                                                                                                                                                          | Never override. Lift the block when the source is right, or pick a target with migration `1040_v2_withheld_rows.sql`                                                                                                        |
| `closed_account_components_present`                                                                                                                                                                                                                                                                                                                                                                                     | refused   | A deleted account has components left to withdraw, and the target would show them                                                                                                                                                                         | Never override. Run `recover` until the code is gone, or pick a target that states the protection                                                                                                                           |
| `slot_withdrawals_present`                                                                                                                                                                                                                                                                                                                                                                                              | refused   | A component behind an old card or share was withdrawn, and the target does not state `withdrawn_versions_in_shares`                                                                                                                                       | Keep the serving image and pause component writes, or pick a target that states the protection. The override passes one case, given below                                                                                   |
| `migration_digest_differs`                                                                                                                                                                                                                                                                                                                                                                                              | refused   | The two sides have different files under one migration name, or the store's row has no digest                                                                                                                                                             | Pick another target. Override only when `git diff <target> <serving> -- <file>` shows the same statements                                                                                                                   |
| `migration_unrecorded`                                                                                                                                                                                                                                                                                                                                                                                                  | refused   | The other image has a migration the store never recorded, so the commits have different histories                                                                                                                                                         | Never override. Pick a target on the serving image's history                                                                                                                                                                |
| `migration_absent`                                                                                                                                                                                                                                                                                                                                                                                                      | refused   | The store recorded a migration that this deploy does not have                                                                                                                                                                                             | Never override. Deploy a commit that has the file with the recorded digest                                                                                                                                                  |
| `history_ambiguous`                                                                                                                                                                                                                                                                                                                                                                                                     | refused   | The store applied a migration the other image lacks before one that both have                                                                                                                                                                             | Never override. Pick another target                                                                                                                                                                                         |
| `migration_unapproved`                                                                                                                                                                                                                                                                                                                                                                                                  | refused   | A migration of the newer image has no rollback approval (`_ROLLBACK_SAFE` in `src/dfo_apis/stores/database/migrate.py`)                                                                                                                                   | Never override. On a rollback, pick a target that has the migration. If a failed deploy left the migration jobs on an image that never served, point them back and dispatch again. On a deploy, approve the migration first |
| `precondition_rows`                                                                                                                                                                                                                                                                                                                                                                                                     | refused   | Work is running that an approved migration must not overlap                                                                                                                                                                                               | Never override. Let it end and dispatch again                                                                                                                                                                               |
| `does not state the protection`                                                                                                                                                                                                                                                                                                                                                                                         | refused   | A deploy drops a protection that a deployed image states                                                                                                                                                                                                  | Deploy a commit that keeps it. The override passes it only when the line says that the serving commit lacks it too                                                                                                          |
| `manifest_invalid`                                                                                                                                                                                                                                                                                                                                                                                                      | unchecked | The other image's list of migrations is empty or malformed                                                                                                                                                                                                | Dispatch again. If it repeats, read the `error`                                                                                                                                                                             |
| `store_unreadable`                                                                                                                                                                                                                                                                                                                                                                                                      | unchecked | The store could not be read                                                                                                                                                                                                                               | Fix the connection or the migrator's access, and dispatch again                                                                                                                                                             |
| `config_invalid`                                                                                                                                                                                                                                                                                                                                                                                                        | unchecked | The job ran the wrong migrate module                                                                                                                                                                                                                      | Fix the job's image or args, and dispatch again                                                                                                                                                                             |
| No code                                                                                                                                                                                                                                                                                                                                                                                                                 | unchecked | Something else could not be read, and the line names it: split traffic, diverged commits, an image without a build commit, or an execution that did not start                                                                                             | Fix the named cause and dispatch again                                                                                                                                                                                      |
| `outcome=serving_changed`                                                                                                                                                                                                                                                                                                                                                                                               | unchecked | Another deploy ran during the rollback                                                                                                                                                                                                                    | Freeze pushes and dispatch again                                                                                                                                                                                            |

The run exits 1, and no override helps, when the **rollback** input disagrees with the two commits, when `override_compatibility` is malformed, or when a deploy cannot move or return a migration job. Correct the input, or point the job back:

```sh
gcloud run jobs update <job> --image=<the image it ran> --region="$REGION" --project="$PROJECT_ID"
```

### Override the check

Leave **override_compatibility** empty unless one of these applies. Read every `refused` and `unchecked` line of both stores first, because one value passes them all.

- `<commit>`, the full commit that the run deploys, passes the refusals that may be overridden, and the first deploy of a fresh project, whose service still runs the `gcr.io/cloudrun/hello` placeholder.
- `<commit> unread` also passes what could not be read. Withdrawn data may then be shown again. Use it only when an outage leaves no other way back, after a second run and an attempt to fix the cause. Before a deploy, compare the protections of both commits by hand with `python3 .github/scripts/migration_manifests.py --honours COMMIT`. Once the cause is fixed, dispatch again without the word.

Neither passes a code marked **Never override**. An image from before these codes exits 3 for every refusal: read its log, and use `unread` only when each code there may be overridden.

`slot_withdrawals_present` may be overridden only for a target that has the protection and is older than the line that states it. The step tests this itself, and the command prints `protected` for such a target:

```sh
git merge-base --is-ancestor 9a682acbe "$TARGET" &&
  ! git merge-base --is-ancestor 699197f2b "$TARGET" && echo protected
```

**To revert a protection that never served**, when a failed deploy left it on the migration jobs, dispatch with **rollback** cleared and `target_sha` and **override_compatibility** both set to the revert's commit. This is safe only when that refusal is the only `refused` or `unchecked` line. Keep any migration file that the failed deploy applied.

**If the service was created again over stores in use**, its placeholder image cannot be compared, and a commit without a protection is refused. Deploy a commit that has it. If it must be one without, dispatch it with **rollback** selected and `<commit> unread`, so that the migration jobs' image asks the stores.

## Roll back

Pick a target that is an ancestor of the branch tip. After the first takedown, the target must state every protection. So before the first takedown in production, two releases that state them must have served ([takedown.md](takedown.md), "A way back before the first takedown").

1. Read [What an older image does](#what-an-older-image-does). For a target that reads the v2 settings, check that they are still set ([The v2 settings that earlier images read](#the-v2-settings-that-earlier-images-read)).

1. Stop a running `admin write-names`. For a target without `GET /internal/refresh`, remove the liveness probe that calls it, or Cloud Run keeps restarting the target's instances ([graph-release.md](graph-release.md)).

1. Pause the origin catalogue trigger ([Pause and prove the origin catalogue](#pause-and-prove-the-origin-catalogue)). On the target's image the job builds again, and builds a refused catalogue on every run.

1. Freeze pushes to the branch, since any push deploys over the rollback. Keep the id that this prints:

   ```sh
   BRANCH=main
   gh api -X POST repos/DevelopmentFinanceObservatory/apis/rulesets --jq .id --input - <<JSON
   {"name": "freeze-$BRANCH", "target": "branch", "enforcement": "active",
    "conditions": {"ref_name": {"include": ["refs/heads/$BRANCH"], "exclude": []}},
    "rules": [{"type": "update"}]}
   JSON
   ```

1. Dispatch the environment's workflow from the branch tip, here for production. Use `deploy-dev.yml` with `dev`, or `deploy-v2.yml` with `v2`:

   ```sh
   gh workflow run deploy-prod.yml --repo DevelopmentFinanceObservatory/apis --ref main \
     -f rollback=true -f target_sha=<commit>
   ```

1. When the run ends, [keep the rollback](#keeping-a-manual-rollback).

1. Prove the origin catalogue and resume its trigger. If the run stopped before traffic moved, resume at once. If the job refuses or fails on the target's image, leave the trigger paused and roll forward: the build that the run verified keeps serving.

A rerun of a rollback that already moved traffic skips the check and finishes the remaining steps.

### Keeping a manual rollback

While the workflow is enabled, the next push deploys over the rollback. Disabling it stops new runs, but not one that is queued or waiting. So once the rollback has ended, disable the workflow, cancel every run that the second command lists, then lift the freeze:

```sh
gh workflow disable deploy-prod.yml -R DevelopmentFinanceObservatory/apis
gh run list -R DevelopmentFinanceObservatory/apis --workflow deploy-prod.yml --json databaseId,status -q '.[] | select(.status != "completed")'
gh run cancel <databaseId> -R DevelopmentFinanceObservatory/apis
gh api -X DELETE repos/DevelopmentFinanceObservatory/apis/rulesets/<id>
```

To roll forward, enable the workflow and dispatch it, since enabling starts no run. On v2, add `-f rollback=false -f target_sha=<the branch tip>`:

```sh
gh workflow enable deploy-prod.yml -R DevelopmentFinanceObservatory/apis
gh workflow run deploy-prod.yml -R DevelopmentFinanceObservatory/apis --ref main
```

### What an older image does

The check does not refuse a rollback for these reasons, and each asks for work after the roll forward. They concern images older than the first build that serves `/api` and `/v2` together in production.

- **Takedowns.** An image without `1029_v2_dataset_block.sql` or `1032_v2_takedown_cause.sql` can leave the same figures public under another id, or leave a dataset free, and still report `purged`. Repeat with `--again` every takedown made meanwhile. Run neither `admin migrate-pins` nor `admin backfill-cited-frames` on such an image, since both can import withdrawn figures.
- **Files with the names.** An image without the named Parquet (`data` in a version's `files`) answers 400 to `format=frame`, and its builds have ids in place of names. Keep the website on version 1 meanwhile, and run [`admin write-names`](#files-with-the-names) afterwards.
- **Calculations.** An image that does not know a member of a calculation step builds such datasets wrongly under the same id. [Mark them stale](#after-a-rollback-past-a-change-to-the-steps-of-a-calculation) afterwards.
- **Re-keyed recipes.** An image that does not hash left-out members refuses to store a re-keyed recipe. Undo each re-key before traffic moves ([Recipes](#recipe-migration-to-schema-version-2)).

On an earlier image with `DFO_TAKEDOWN_COMPONENTS` off, takedowns stay unfinished (exit 4) and `admin withdraw` does nothing (exit 1). Keep each command it prints, and repeat it once the setting is on, until it exits 0. `recover` names unfinished takedowns. It does not name a refused `admin withdraw`.

Run `admin migrate-pins`, `admin takedown`, `admin load-id-map`, `admin prove-ops` and `admin write-names` only on the image that serves, and never during a migration.

### Roll back to an image without v2

This is open only while neither store has v2 state, and the check decides that. The way back ends for good with the first v2 job, version, definition, component, share of an answer, `account:` pin, takedown or operator withdrawal. Commands such as `admin load-id-map` and `admin prove-ops` also write such state. After that, [move the readers back](#switch-the-readers-back-to-v1).

### Roll back a target without dfo_data_tools

A target whose tree lacks `packages/dfo-data-tools/src/dfo_data_tools` cannot run the workflow's catalogue and release steps, so the dispatch refuses it with `rollback_target_layout`. Roll back by hand, from an image that an earlier deploy pushed.

1. Freeze pushes, pause the origin catalogue trigger, and disable the workflow.

1. Run the check by hand, with `gcloud` and `docker` logged in to the project and its registry:

   ```sh
   TARGET=<the full commit to roll back to>
   MODE=rollback TARGET="$TARGET" GITHUB_OUTPUT=/dev/null \
     JOB_DATASETS="$JOB_DATASETS_MIGRATE" JOB_PRESENTATION="$JOB_PRESENTATION_MIGRATE" \
     SERVICE="$SERVICE_APIS" REGION="$REGION" PROJECT_ID="$PROJECT_ID" \
     .github/scripts/deploy_compatibility.sh
   ```

   It refuses. Run both logging queries that it prints. Go on only when `migration_unapproved` is the only code and neither store is unchecked. Any other code names state that the older image mishandles.

1. If the target cannot read callers named `user:`, set `API_KEYS_ENABLED=false` on the website and move the website to a new revision first. Otherwise the target refuses every write that names such a caller.

1. Move the services, then the jobs. Do not run the older commit's workflow, whose `settle` step rewrites `user:` and `account:` pins for good:

   ```sh
   IMAGE="$REGION-docker.pkg.dev/$PROJECT_ID/$AR_REPO/dfo-apis:$TARGET"
   gcloud run services update "$SERVICE_WORKER" --image="$IMAGE" --region="$REGION" --project="$PROJECT_ID" --quiet
   gcloud run services update "$SERVICE_APIS" --image="$IMAGE" --region="$REGION" --project="$PROJECT_ID" --quiet
   SERVICE="$SERVICE_APIS" REGION="$REGION" PROJECT_ID="$PROJECT_ID" \
     JOBS="$JOB_ORIGIN_CATALOGUE $JOB_GRAPH_RELEASE $JOB_SEARCH_CATALOGUE $JOB_DATASETS_REFERENCE_GATE" \
     .github/scripts/deploy_reconcile.sh
   gcloud run jobs update "$JOB_ORIGIN_CATALOGUE" --args=-m,origin_catalogue.job --region="$REGION" --project="$PROJECT_ID" --quiet
   gcloud run jobs update "$JOB_GRAPH_RELEASE" --args=-m,graph_release.job --region="$REGION" --project="$PROJECT_ID" --quiet
   ```

   Use the script for the jobs, not the image tag. A job set by tag never matches the digest that serves, so the next push would deploy over the rollback. The maintenance and migration jobs stay on the newer image.

1. Take no version down while the older image serves. Deploy the current commit again before API keys are turned back on.

### Pause and prove the origin catalogue

Pause the trigger, check that it reads `PAUSED`, and wait until the listing prints nothing. A full build can run for two hours. An alert about missing heartbeats can fire meanwhile.

```sh
gcloud scheduler jobs pause "$JOB_ORIGIN_CATALOGUE-tick" --location="$REGION" --project="$PROJECT_ID"
gcloud scheduler jobs describe "$JOB_ORIGIN_CATALOGUE-tick" --location="$REGION" --project="$PROJECT_ID" --format='value(state)'
gcloud run jobs executions list --job="$JOB_ORIGIN_CATALOGUE" --region="$REGION" --project="$PROJECT_ID" \
  --limit=100 --format='value(name,status.completionTime)' | awk -F'\t' '$2 == ""'
```

To prove that the published catalogue is the one the serving image would build now, first check that the two images printed here are the same, then run the job once:

```sh
SERVICE="$SERVICE_APIS" REGION="$REGION" PROJECT_ID="$PROJECT_ID" .github/scripts/serving_image.sh
gcloud run jobs describe "$JOB_ORIGIN_CATALOGUE" --region="$REGION" --project="$PROJECT_ID" \
  --format='value(spec.template.spec.template.spec.containers[0].image)'
RUN=$(gcloud run jobs execute "$JOB_ORIGIN_CATALOGUE" --region="$REGION" --project="$PROJECT_ID" --async --format='value(metadata.name)')
```

When that execution has ended, compare the identity it logged with the published ones:

```sh
IDENTITY=$(gcloud logging read "labels.\"run.googleapis.com/execution_name\"=\"$RUN\" AND jsonPayload.event=(\"origin_catalogue_job_noop\" OR \"origin_catalogue_job_published\" OR \"origin_catalogue_job_un_retry_failed\")" \
  --project="$PROJECT_ID" --freshness=1d --format='value(jsonPayload.identity)')
for POINTER in $(gcloud storage ls "gs://$JOB_ORIGIN_CATALOGUE-$PROJECT_ID/format-*/current.json"); do
  gcloud storage cat "$POINTER" | jq -e --arg id "${IDENTITY:?no identity logged yet}" '.identity == $id' >/dev/null && echo "published: $POINTER"
done
```

One `published:` line is the proof. Logs can take a minute to arrive. If there is no identity or no match, read the run's `origin_catalogue_job_skipped`, `_refused`, `_failed`, `_discarded` or `_lost_publish_race` line, settle the cause ([origin-catalogue.md](origin-catalogue.md)), and run the job again with the trigger still paused. To end the pause, use the first two commands with `resume` in place of `pause`, and check for `ENABLED`.

## Switch to the build without version 1

The `infra` repository's `docs/switch-to-v2.md` gives the order across all services. An environment first runs a build that serves `/api` and `/v2` together, and the README of the commit that build runs (its replies name it in `x-dfo-commit`) has the steps for that time, such as the closing of the assistant. This build serves `/v2` alone and comes last.

### Replace the build that serves v1 and v2

Before this build first deploys to an environment:

1. Run `admin sweep-export-claims` once more on the old image, then apply the `infra` change that deletes its schedule. This build has no such task.

1. Release the assistant at `ai` commit `6bc409252` or later, and do not roll it back past that commit while this build serves. An older one looks for internal routes in `GET /v2/openapi.json` at start, does not find them, and fails.

1. In the image that serves both versions, run `datasets-maintenance backfill-frame1`, then the same with `--verify`. `versions`, `unconvertible` and `hashless` must be 0 ([Row digests](#row-digests)). This build has no such command, and nothing in its deploy checks that it ran.

1. Check that this prints 0, or migration `1043_v2_version_rows_digest_required.sql` stops the deploy:

   ```sql
   SELECT count(*) FROM datasets.v2_version WHERE facts ->> 'rows_sha256' IS NULL;
   ```

### What each environment needs before this build runs

Each of these has to be true before the first deploy:

- **Callers prove themselves by account.** `DATASETS_SERVICE_TOKEN_AUDIENCE` is the URL of the apis service without a path. `DATASETS_PRINCIPAL_ACCOUNTS` lists the accounts of each grant, in lower case: `refresh` for the website and `ai`; `publish` for `ai`; `component_accounts` for the website; `verify` for the replay job; `records` for the topics job. On dev, the nightly evaluation needs `publish` and `records`, and the repository secret `EVAL_NIGHTLY_WIF_SA` names its account. Before this build, `DATASETS_PRINCIPAL_SOURCE` is `account`, and the request log shows each account's grants in `principal_account_grants`. Without the audience or an account with a grant other than `records`, the service does not start, and the previous revision keeps serving.
- **Visitor tokens can be checked.** `DFO_TOKEN_KEYS_FILE` and `DFO_TOKEN_ISSUER` are set (`token_verify_keys_version` in `infra`).
- **All three surfaces are on:** `DFO_DATASETS_SURFACE`, `DFO_GRAPH_SURFACE` and `DFO_PRESENTATION_SURFACE`.
- **The schedules run:** `recover` every five minutes, and `reconcile-slot-holds` every day. The `render-ahead` schedule is removed, since this build has no such task.
- **Takedowns reach components.** `DFO_TAKEDOWN_COMPONENTS` is `true` on the maintenance job, `datasets_takedown_image` and `datasets_takedown_operators` are set in `infra`, and in production the Cloudflare token and zone.
- **Live shares have their holds.** `reconcile-slot-holds` exited 0 with `DFO_V2_LIVE_SLOT_PASS` on, in an image that reads that setting. A share without a hold can lose its version when that expires. If this build serves first, run the job at once.
- **Every dataset can be found.** `admin repair-definition-rows --dry-run` gives `rewritten` 0 and `deleted` 0 ([Definition rows](#definition-rows-stored-in-another-form)).
- **Every cited figure is kept.** `admin backfill-cited-frames` and then `admin cited-frames-gate` exited 0 ([Cited frames](#cited-frames)). Run both again once this build has all the traffic, within 30 days of the first run.
- **Migration `1009_component_intent_fill.sql` is applied.**
- **The files and shares of version 1 are checked** ([below](#check-the-files-that-version-1-links-name)).

Keep the v2 settings, `DATASETS_PRINCIPAL_SOURCE` at `account` and the shared secrets in `infra` until nobody wants to roll back to an image that reads them. Only then apply the clean-up that deletes them.

### The v2 settings that earlier images read

This build ignores these settings. An image whose `src/dfo_apis/app.py` contains `v2_mount_service` reads them and treats an unset one as off. `infra` sets them in `v2_settings` of the apis stack, for the service, the worker and every job.

| Setting                                                                          | Without it, an earlier image                                                           |
| -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| `DFO_V2_MOUNT_SERVICE`, `_DATASETS`, `_JOBS`, `_SEARCH`, `_GRAPH`, `_COMPONENTS` | Does not serve that group of `/v2` routes                                              |
| `DFO_V2_COMPONENT_WRITES`                                                        | Refuses component writes                                                               |
| `DFO_V2_KEEPING`                                                                 | Keeps no `/v2` version for a version 1 pin, card or share                              |
| `DFO_V2_LIVE_SLOT_PASS`                                                          | Moves no live chart to newer data, and `reconcile-slot-holds` ends the holds of shares |
| `DFO_V2_IDENTITY`                                                                | Has no `POST /v2/datasets`, and answers questions with 503                             |
| `DFO_V2_DEFINITION_ROWS`                                                         | Stores no definition for the datasets that Search names                                |
| `DFO_V2_ANSWER_SHARES`, `DFO_V2_ANSWER_MEMO`                                     | Serves no share of an answer, and saves no answers                                     |
| `DFO_ADMISSION` (value `classes`)                                                | Seats requests by module                                                               |
| `DFO_EMIT_V2_PATHS`                                                              | Writes `/v2` links. The value `false` gives `/api` links                               |
| `DATASETS_PRINCIPAL_SOURCE` (value `account`; set apart from `v2_settings`)      | Admits only callers that send a shared secret                                          |

Before a rollback to such an image, list what is set, and put back in `infra` what is missing:

```sh
{
  for SERVICE in "$SERVICE_APIS" "$SERVICE_WORKER"; do
    gcloud run services describe "$SERVICE" --region="$REGION" --project="$PROJECT_ID" --format=json
  done
  gcloud run jobs describe "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" --format=json
} | jq -r '.metadata.name as $name | .. | objects | .env? // empty | .[]
  | select(.name | test("^(DFO_V2_.*|DFO_ADMISSION|DFO_EMIT_V2_PATHS|DATASETS_PRINCIPAL_SOURCE)$"; "i"))
  | "\($name) \(.name)=\(.value // "(from a secret)")"'
```

Change the settings in `infra`, since an apply puts back a value that was changed by hand. An image does not start with `DFO_V2_LIVE_SLOT_PASS` on and `DFO_V2_KEEPING` off. Turn on `DFO_V2_LIVE_SLOT_PASS` only after `reconcile-slot-holds` exits 0, and run that task again afterwards.

### Switch the readers back to v1

Once the clients use `/v2`, going back moves the clients and leaves the API's image and settings as they are. This build has no `/api`, so first roll back to one that serves both versions, with the v2 settings on.

1. Check on that revision that old searches, stored versions and shares still read. A healthy start alone does not prove it.
1. Put the website back with the settings that "Going back from v2" in its `docs/development.md` names.
1. If the assistant has to go back too, follow "Rolling back from `/v2`" in `ai`'s `deploy/README.md`. It closes Studio, restores the conversations, drops the triggers, and only then serves the previous image. Any other order loses conversations. Until the reopen, apply nothing to `infra`'s `ai` stack, since an apply opens Studio.

Keep the component and datasets routes of `/v2` on: component pages, embeds, files, citation links, account deletion and stored conversations use them.

## Maintenance tasks

`datasets-maintenance` runs as the job `JOB_DATASETS_MAINTENANCE`. The head of `src/dfo_apis/maintenance/cli.py` describes every task, its log lines and its exit statuses. The examples below use this function:

```sh
maintain() {
  gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" --wait --args="$1"
}
maintain admin,migrate-pins,--dry-run
```

`gcloud` splits the arguments on commas and refuses an argument that comes twice, so write options as `--option=value`. When a value has a comma, name another separator: `maintain "^;^admin;migrate-pins;--accept-blocked=spec_a@cv_b=rows compared, none withdrawn"`.

A run can write to production. Do the dry run first where a task has one, and get the service owner's approval.

The worker and the maintenance job need 6 GiB at the default fold limits. With less they refuse to start, and `DATASETS_ALLOW_LEDGER_PAST_MEMORY=1` overrides that.

### recover and age-operations

Keep the five-minute `recover` schedule on in every environment, since nothing else finds a lost job. It also finishes keeps and account deletions, and maps old cards. When it logs one of these, act:

| Event                                                                    | What to do                                                                                                       |
| ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| `datasets_withdrawals_unpurged`                                          | Run `admin takedown` again for each version. It is an `ERROR` after 24 hours.                                    |
| `datasets_withdrawn_objects_found`                                       | Run `admin takedown` again for each version, which removes the file.                                             |
| `datasets_revoked_pins_unwithdrawn`                                      | Take each version down. Give the wrong source rows in `--rows` when no takedown named the version.               |
| `datasets_takedowns_unfinished`, `datasets_takedown_searches_unfinished` | Run the command on the line.                                                                                     |
| `datasets_task_lookups_denied`                                           | Give the job's account `cloudtasks.tasks.get` on the named queue. Until then no waiting job there is sent again. |
| `datasets_task_lookups_failed`, `datasets_job_listings_failed`           | The next run tries again. If it repeats, check Cloud Tasks or the datasets store.                                |
| `datasets_recovered` with `failed_steps` or `failed_account_deletions`   | Read the `datasets_maintenance_failed` line of the step. The next run tries again.                               |

`datasets_live_builds_left` and `datasets_pinned_checks_left` are normal: work waits for a free place in the queue. So is a `WARNING` on `datasets_place_lists_rechecked` from `age-operations`, which tries again the next day.

### The component pass

After a publication, a pass moves live cards to the new version. It reads labels from the graph and reports on `component_pass_report`.

- `graph=unavailable`: the pass waits and repeats by itself until the graph answers.
- `component_pass_graph_credential_refused` on two runs in a row: fix the credential for the graph. A single line can be one failed token.
- `graph=ok` with `hung_reads` above 0 on each attempt: the graph is overloaded, or the UN's server hangs. The held cards stay on their version until the next publication, or an edit of a card on the dataset.
- `near_bound`: these cards are close to the 2 MiB limit, and answer 422 `select_limit_exceeded` if a label grows past it.

Before component writes turn on in an environment, check that the mixer answers one small node read (`Class`, `->typeOf`) within two seconds.

### Rebuild after a build fix

A fix to the build code leaves stored versions as they are. If the fix reaches every dataset, raise `BUILD_RULES` in `src/dfo_apis/stores/database/stored_facts.py`. An edit of `series_prices.toml`, or of the UN declarations or exclusions in `registry.toml`, makes its datasets due by itself. For a fix that reaches some datasets, mark them:

1. Wait until no instance of the old image serves, and take that instant as `--before`. Choose the narrowest options: `--operation` for a fault in a calculation step, or `--source`, `--variable`, `--shape` or `--empty` for a fault in reading base data, whose derived datasets follow.

   ```sh
   maintain admin,mark-stale,--before=2026-12-22T10:00:00Z,--operation=growth
   ```

1. Compare `heads` on the `datasets_stale_marks_planned` line with what the fault explains. `without_source` counts datasets that `--source` cannot select, so select those by `--variable`, `--shape` or `--empty`. If `blocked_stale` is above 0, marking would turn answers of blocked datasets into 410: lift those blocks first if the source is corrected, or narrow the options.

1. Mark, with the value of `heads`. If the run exits 1, count again when there are more heads than you gave, and otherwise repeat the same command:

   ```sh
   maintain admin,mark-stale,--before=2026-12-22T10:00:00Z,--operation=growth,--apply=42
   ```

1. Count again 30 minutes after the rollout finished, with the same options, since a build of the old image can publish until then. Mark again unless `heads` is 0. After a later lift of a block, do the same.

A marked dataset is built at the next request. Links to stored versions keep working, and daily passes build what live shares and components read. A build with other rows publishes a new version, and the old one stays at its link until it expires, so take it down if nobody should read it. A dataset whose input is fixed to a version goes on reading that version: post it again over the new one.

A mark does not repair a fault in facts or labels when the rows stay equal, and no command rewrites a kept version. Do not use a takedown for this, since it breaks the version's links.

#### After a rollback past a change to the steps of a calculation

An older image ignores a step member that it does not know, and builds another calculation under the same id. Roll forward first, since a mark under the older image repeats the fault. Then mark with the instant that rollout finished:

```sh
maintain admin,mark-stale,--before=2026-12-22T10:00:00Z,--operation=aggregate,--operation=rank,--operation=compare
```

### Identity map

The identity map sends each version 1 dataset id to its `/v2` id. To build it, each service writes the ids it stores, a rehearsal decides which of them map, and two commands load the result. Load it before `admin migrate-pins`, and again for ids made since.

**Loading ends the way back to an image without v2.** Each command warns with `datasets_way_back_ended` and does not refuse.

1. Use the commit of the image that will load the map, for every step. `admin load-id-map` refuses a rehearsal made with another taxonomy.

   ```sh
   IMAGE=$(gcloud run jobs describe "$JOB_DATASETS_MAINTENANCE" --region="$REGION" --project="$PROJECT_ID" \
     --format='value(template.template.containers[0].image)')
   COMMIT=$(docker buildx imagetools inspect "$IMAGE" --format '{{json .Image}}' |
     jq -r '(if has("config") then . else ."linux/amd64" end).config.Env[] | select(startswith("DFO_BUILD_COMMIT=")) | sub("^DFO_BUILD_COMMIT="; "")')
   git checkout --detach "$COMMIT"
   RELEASE=$(gzip -dc src/dfo_apis/stores/specs/taxonomy/cutover.json.gz | jq -r .release)
   ```

1. Collect the three parts. The apis job needs `datasets_backfill_reads_ai_frames` set to `true` in `infra`. The website's account may write only under `website-identity-references/`. If that grant is missing, apply the website stack, and add none by hand. `ai`'s `deploy/README.md` ("Identity reference export") and the website's `docs/development.md` ("Identity reference collector") describe their commands and the images the jobs need.

   ```sh
   WORKING="gs://$DATASETS_ARTIFACT_BUCKET_WORKING"
   AI_BUCKET="$PROJECT_ID-ai-materialisation-store"
   SET="identity-$(date -u +%Y%m%dT%H%M%SZ)"
   maintain "admin,collect-identity-references,--ai-bucket=$AI_BUCKET,--out=$WORKING/maintenance-inputs/$SET/apis.jsonl"
   gcloud run jobs execute "$SERVICE_AI-cited-frames-export" --region="$REGION" --project="$PROJECT_ID" --wait \
     --args="-m,harness.identity_references_export,--release,$RELEASE,--out,gs://$AI_BUCKET/exports/identity-references/$SET/ai.jsonl"
   gcloud run jobs execute "$LIBRARY_SHARE_CHECK_JOB_WEBSITE" --region="$REGION" --project="$PROJECT_ID" --wait \
     --args="dist/collect-identity-references.cjs,--release,$RELEASE,--out,$WORKING/website-identity-references/$SET/website.jsonl"
   ```

   The apis collector stops on a table or column it does not know. Declare it in `src/dfo_apis/maintenance/identity_snapshot.py`, or a new table in `CREATED_BY` of `identity_parts.py`. If a known table is missing and its migration was applied, restore the table. Do not apply the file again: that makes an empty table, and references go missing.

1. Copy the parts to a private folder, join them and rehearse:

   ```sh
   uv run python -m scripts.identity_assemble apis.jsonl ai.jsonl website.jsonl --out snapshot.json
   uv run python -m scripts.identity_pilot snapshot.json > pilot-report.json
   ```

1. Settle each thing the assembler refuses. An id, version or column that a collector does not extract belongs in that collector if it is a stored reference. A store with few known ids, or many references of unknown options, can mean that a collector read the wrong environment. Otherwise pass the `--accept-...` option that fits (`--help` lists them). Then read the lists under `reported_without_stopping`, and `collisions` in the report. For each collision, build the old ids on one release and compare their rows. A held id gets no mapping.

1. Copy both files to the working bucket and load them:

   ```sh
   gcloud storage cp pilot-report.json snapshot.json "$WORKING/maintenance-inputs/$SET/"
   REPORT_SHA256=$(shasum -a 256 pilot-report.json | cut -d' ' -f1)
   SNAPSHOT_SHA256=$(shasum -a 256 snapshot.json | cut -d' ' -f1)
   INPUTS="--bucket=$DATASETS_ARTIFACT_BUCKET_WORKING,--snapshot=maintenance-inputs/$SET/snapshot.json,--snapshot-sha256=$SNAPSHOT_SHA256"
   maintain "admin,load-id-map,$INPUTS,--report=maintenance-inputs/$SET/pilot-report.json,--report-sha256=$REPORT_SHA256"
   ```

   Exit 1 means a refused mapping: read `conflicting` and `source_missing`. Stop when a `source_missing` id has a stored version.

1. List the datasets that the calculations (`ops_`) read. `parents.json` names them under `parents`, each id with its definition. Post each to `POST /v2/datasets` as `{"id": ..., "definition": ...}`, since a dataset without group totals has no row until then, and build its version. Without the `id` the route can drop a unit or `party_totals`, and then stores another dataset. An earlier image has the route only while `DFO_V2_IDENTITY` is on. Until then, build the datasets that exist, and do the rest and the proof again afterwards:

   ```sh
   PARENTS="$WORKING/maintenance-inputs/$SET/parents-$(date -u +%Y%m%dT%H%M%SZ).json"
   maintain "admin,prove-ops,$INPUTS,--dry-run,--out=$PARENTS"
   gcloud storage cp "$PARENTS" parents.json
   ```

1. Prove and map the calculations:

   ```sh
   PROVED="$WORKING/maintenance-inputs/$SET/prove-ops-$(date -u +%Y%m%dT%H%M%SZ).json"
   maintain "admin,prove-ops,$INPUTS,--map,--out=$PROVED"
   gcloud storage cp "$PROVED" prove-ops.json
   ```

   It exits 1 while any bare `ops_` id is unproven or held, and `prove-ops.json` gives the reason. It wrote the report if the log has a `datasets_ops_proved` line. Set `PROVED` again before each run, since an object with another report is refused. Without `--out` the report is one line in the log, which Cloud Logging cuts at 256 KB. A recipe whose figures `/v2` changes stays unproven as `rows_differ`. This command needs `DATASETS_GRAPH_BASE_URL`, `DATASETS_SDMX_BASE_URL` and `ORIGIN_CATALOGUE_URI` as the API has them.

**To load again**, run the rehearsal with `--ops-outcomes prove-ops.json`, the report that `prove-ops` gave for the same snapshot. Otherwise the calculations already proven count as `conflicting`.

In `reported_without_stopping`, run the apis collector again when `gone_objects` is above 0, check that each version under `identity_v2_versions` belongs to its id, find out who made each table under `unlisted`, and expect `uncreated` 0 after the switch. Do not delete the files under `unnamed_frames`, which can be the only copy of a calculation.

Grouped versions are left out of the map, so their old links answer 404 on `/v2` and name the whole dataset in `next`.

### Extend the identity taxonomy

When `check-families` names a source, export the taxonomy from the release and the catalogue that the environment serves, from a clean checkout. Existing ids do not move. Both must come from the same import. The format numbers are `FORMAT` in `dfo_data_tools.release.format` and `CATALOGUE_FORMAT` in `reader_formats.py`.

```sh
RELEASE=$(gcloud storage cat "${GRAPH_RELEASE_URI}format-6/current.json" | jq -r .release_id)
BUILD=$(gcloud storage cat "${ORIGIN_CATALOGUE_URI}format-8/current.json" | jq -r .build_id)
gcloud storage cp "${GRAPH_RELEASE_URI}manifests/$RELEASE.json" manifest.json
INDEX=$(jq -r '.parts[] | select(.name == "code_index_blocks") | .sha256' manifest.json)
gcloud storage cp "${GRAPH_RELEASE_URI}parts/$INDEX.json.gz" index.json.gz
python -m scripts.identity_taxonomy index.json.gz --manifest manifest.json \
  --catalogue "$ORIGIN_CATALOGUE_URI" --catalogue-build "$BUILD" \
  --release-root "$GRAPH_RELEASE_URI" --parts-dir "$(mktemp -d)" \
  --write src/dfo_apis/stores/specs/taxonomy
python contract/tools/validate_identity_rules.py --baseline origin/v2
```

Commit the change and deploy it.

### Pinned versions

`admin migrate-pins` keeps each version that a version 1 pin holds as a `/v2` version, and `/v2` then answers the old pair with a 308. Run it on the serving image, after `admin load-id-map` and before `admin backfill-cited-frames`: the dry run, the real run, and the real run again, which must give `migrated` 0. Follow it with [`admin write-names`](#files-with-the-names).

Run it again just before the second pass of `admin backfill-cited-frames`, after the website that reads `/v2` alone serves, and last before an image without `/api` serves. Give the same accept options on every run, since none remembers them. It exits 0 only when each pin is kept, out of scope or accepted. Each pin left has a `datasets_pin_unmigrated` line:

| Outcome                                  | What to do                                                                                                                                                                                                                                                                   |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `revoked`, `holder_gone`, `withdrawn`    | Nothing. These do not fail the run.                                                                                                                                                                                                                                          |
| `dataset_unmapped`                       | Find why `admin load-id-map` left the id out. An id made since needs a new snapshot. If it stays behind, `--accept-shortfall=dataset_unmapped`.                                                                                                                              |
| `derived_frame`, `derived_rendering`     | A calculation, or a grouped version, which has no place in the map. `--accept-shortfall=` with the outcome.                                                                                                                                                                  |
| `dataset_blocked`                        | Compare the rows with the withdrawn ones. If they have a withdrawn figure, take the version down, which sets a block again. If not, `--accept-blocked=DATASET_ID@VERSION_ID=REASON`, with the `subject_id` and `content_version` of the line.                                |
| `frame1_only`                            | Run `backfill-frame1` in the build that serves both versions, then this again.                                                                                                                                                                                               |
| `keep_in_flight`, `keep_failed`, `error` | Run it again. For `error`, read the traceback.                                                                                                                                                                                                                               |
| `objects_missing`, `rows_unproven`       | Read the pair's `action` in a dry run of `admin backfill-cited-frames`. `backfilled` means that it will be kept from `ai`'s copy. This command then goes on to exit 1 for that pin, and the gate passes it as `kept`. For any other action, stop and find out what happened. |
| `no_manifest_facts`, `mapping_conflict`  | Stop, and find out what happened to the version or which of the two is right.                                                                                                                                                                                                |

An accepted shortfall covers every pin under that outcome, and only an image with `/api` serves those versions. No option accepts the refusals `no_pins` (check the databases), `id_map_empty` (load the map first), `nothing_proven` or `graph_release_unavailable`.

### Row digests

A takedown finds equal rows by their digest, so every `/v2` version must have `rows_sha256` in its `facts`. Migration `1043` stops a deploy when one has none, and the log names `v2_version_rows_digest_check`. No image writes such a version, so find out what did before you change the row. A takedown does not clear it.

```sql
SELECT id, dataset_id, built_at FROM datasets.v2_version WHERE facts ->> 'rows_sha256' IS NULL;
```

Versions of `/api` get theirs from `backfill-frame1`, in the build that serves both. Those counted as `unhashable` or `unpresentable` can stay without, and a takedown that needs one ends with exit 4 and names it.

### Definition rows stored in another form

Some early `/v2` images stored definitions in a form that hashes to another id. The routes treat such a row as missing: the dataset answers 404 `dataset_unknown`, and the log names it. `admin repair-definition-rows` rewrites these rows and deletes those that define no dataset. Run it once in each store that such an image served with `DFO_V2_IDENTITY` on, after those revisions have stopped, with `--dry-run` first.

### Cited frames

`admin backfill-cited-frames` keeps every version that a pin, a card, a live share or a stored Studio conversation cites. `admin cited-frames-gate` writes nothing and exits 0 when all are kept. Both read a fresh export of `ai`'s conversations, which they refuse when it is over 24 hours old.

Both also read `ai`'s frame bucket, so first set `datasets_backfill_reads_ai_frames` to `true` in `infra`'s apis stack and apply it. Set it back to `false` after the last run.

```sh
AI_BUCKET="$PROJECT_ID-ai-materialisation-store"
gcloud run jobs execute "$SERVICE_AI-cited-frames-export" --region="$REGION" --project="$PROJECT_ID" --wait \
  --args="-m,harness.cited_frames_export,--bucket,$AI_BUCKET"
```

The log of that execution has an `object:` and a `sha256:` line. Put the path after the bucket in `NAME` and the hash in `SHA256`, then run:

```sh
EXPORT="--ai-bucket=$AI_BUCKET,--conversation-export=$NAME,--sha256=$SHA256"
maintain "admin,backfill-cited-frames,$EXPORT,--dry-run"
maintain "admin,backfill-cited-frames,$EXPORT"
maintain "admin,cited-frames-gate,$EXPORT"
```

Afterwards run [`admin write-names`](#files-with-the-names). Each pair that fails has a line with its class:

| Class                                                                                           | What to do                                                                                   |
| ----------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `kept`, `derived_frame`, `revoked`, `holder_gone`, `requested_only`, `never_served`, `aged_out` | Nothing.                                                                                     |
| `imported`, `v2_version`, `kept_unheld`, `live_unpinned`, `kept_expired`                        | Run the backfill again. It keeps them, unless a `kept_expired` pair has no frame left.       |
| `pinned_in_apis`                                                                                | Run `admin migrate-pins`, then the backfill.                                                 |
| `dataset_unmapped`                                                                              | Load the id, or accept all with `--accept-shortfall=dataset_unmapped`.                       |
| `v2_expired`                                                                                    | No run can restore it. The owner can accept it with `--accept=DATASET_ID@VERSION_ID=REASON`. |
| `dataset_blocked` (an action)                                                                   | As for [pinned versions](#pinned-versions). Only the backfill takes `--accept-blocked`.      |
| `unresolved`, `objects_missing`, `rows_unproven`, `withdrawn`                                   | Stop and read the pair by hand. Nothing accepts these.                                       |

Give the gate the same `--accept` and `--accept-shortfall` options as the backfill. An `--accept` that matches no pair fails the gate. `inventory_empty` means that it read the wrong databases, and `id_map_empty` that the map is not loaded.

Before `/api` stops, open every live share that stays on version 1, since opening it stores its figures again (`admin map-components` lists them by digest). Straight after `/api` stops, run both again on a new export.

While the assistant moves to `/v2`, `ai` has to be closed for the last pass, since it stores conversations all the time. Run `admin migrate-pins`, a new export whose `generated_at` is later than the closing, the backfill and the gate, and let the new assistant serve only when the gate exits 0. The README of the build that serves both versions has the full order.

#### Find a holder from its digest

Logs name a share, component, page or pin by the start of the SHA-256 of its id, because anyone who has the id can open it. A share's digest has 4 hex digits and any other 16. No repair needs the id. To look at one holder, put the digest in its query. The query prints the id, so paste its output nowhere.

```sql
-- A share, in the presentation database. N is the `slot` of the line, or 1 without one.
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

-- A component, a page or a card, in the presentation database
SELECT component_id FROM presentation.component
WHERE encode(sha256(convert_to(component_id, 'UTF8')), 'hex') LIKE 'DIGEST%'
UNION ALL
SELECT id FROM presentation.v2_component
WHERE encode(sha256(convert_to(id, 'UTF8')), 'hex') LIKE 'DIGEST%';

-- A composition, in the presentation database
SELECT composition_id FROM presentation.composition
WHERE encode(sha256(convert_to(composition_id, 'UTF8')), 'hex') LIKE 'DIGEST%';

-- A pin, in the datasets database
SELECT DISTINCT principal FROM datasets.artifact_reference
WHERE encode(sha256(convert_to(principal, 'UTF8')), 'hex') LIKE 'DIGEST%';
```

A share's short digest can fit two shares. The right one has the line's version in slot N, as its card's frame or as the frame it serves. Without a version, compare `card_digest` with the digest of `component_id`, and drop a share made after the line or deleted before it. If two still fit, treat the line as naming both.

### Map old cards and shares to components

`admin map-components` gives each version 1 card and share a component page. Until then an old link keeps its version 1 page. `recover` maps new ones by itself. The first move, and the last one before `/api` stops, are by hand, in this order:

1. Run `admin load-id-map`, `admin migrate-pins`, `admin backfill-cited-frames` and `admin prove-ops --map`.
1. Do a dry run and read its counts: `maintain admin,map-components,--drain,--dry-run`.
1. Store who owns each share, before people can edit component pages, and again for shares made since. The website writes the owners to a private object (its `docs/share-export.md`, "Reconcile owners during the v2 transition"). `maintain admin,map-components,--drain,--owner-export=gs://BUCKET/OBJECT` stores them and maps. Without an owner, nobody can edit the page, and deleting the account leaves the share's text. A second run must give `named` 0 and `page_waits` 0 on `legacy_share_owners`. Delete the object.
1. Run it without `--dry-run`. Repeat it once the builds it queued (`legacy_calculation_builds`) have finished.
1. Before old links move, withdraw each page listed as `slot_not_shown` with `result` `unchanged`, or it shows rows that its share never did. This also ends the share's old link.
1. Before an image without `/api`, settle every `version_withdrawn`.

It exits 1 while any id stays, each named on a `legacy_component_stays_on_v1` line with its digest and `code`:

| Code                                                                                                                                                                | What to do                                                                                                                                                                                                                   |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `frame_unmapped`                                                                                                                                                    | Run `admin backfill-cited-frames` and map again. Leave a card whose data is gone (`aged_out`). For a calculation, read why `admin prove-ops` left it. A live share can [follow a dataset you name](#follow-a-named-dataset). |
| `calculation_unbuilt`                                                                                                                                               | Map again when the queued build has finished. Leave it when a block refuses the dataset.                                                                                                                                     |
| `labels_unread`, `frame_unread`, `keep_unfinished`, `changed_during_map`, `version_unavailable`                                                                     | Run it again. `version_unavailable` can also mean that a stored file of the version is gone: then the id maps once that version has expired.                                                                                 |
| `values_differ`, `periods_differ`, `labels_differ`, `units_differ`, `order_differs`, `settings_differ`, `drawing_refused`                                           | `/v2` draws it differently. Leave it, or fix the cause named in `detail` and map again.                                                                                                                                      |
| `version_withdrawn`                                                                                                                                                 | Build the dataset again, let the slot pass move the card, and map again. A card on a version 1 version or calculation does not move, so its owner has to delete the share or take the card off.                              |
| `failed`                                                                                                                                                            | Read the trace on `component_mapping_failed`.                                                                                                                                                                                |
| `slot_not_shown` (`deferred`), `saved_drawing_unavailable`, `intent_unsupported`, `kind_unsupported`, `too_many_items`, `record_missing`, `frame_gone` (`deferred`) | Leave it.                                                                                                                                                                                                                    |
| `frame_gone` (`mapped` or `unchanged`), `no_figures`                                                                                                                | Nothing. It is mapped, without figures for one item.                                                                                                                                                                         |

`legacy_component_states_differently` and `legacy_component_without_layout` need no action and do not change the exit status.

#### Follow a named dataset

A live share of a grouped dataset, or of a calculation that cannot be proven, can follow a `/v2` dataset with the same data:

1. Read what the share shows, in `datasets.frame_recipe` or `datasets.rendering_name`.
1. Ask `POST /v2/datasets` for the same data, and wait for its build. Write a grouping as an aggregate step. Compare the definition with the recipe yourself, since the next step compares only what the card draws.
1. Write a private object such as `{"SHARE:1": "spec_..."}`, naming each slot without a version or proof. Map with `--drain,--follow=gs://BUCKET/OBJECT`, dry run first, and delete the object.

To undo a wrong name, withdraw the page, which also ends the share's old link.

### Check the website's old share table

Before the website erases its old `share` table, check that each row is in this store. The website writes the ids to a private object ("Erase the old table" in its `docs/share-export.md`). Run `maintain admin,check-old-shares,gs://BUCKET/OBJECT`. It exits 0 when `missing` and `different` on `old_shares_checked` are 0. The website's erase command takes the value of `checked`. Erase nothing on any other result.

### Check the files that version 1 links name

The website answers old file addresses with the stored file. Before this build serves, run `maintain admin,check-cited-files`, in an image that has the command. It exits 0 when `quarantined`, `unknown`, `missing` and `changed` on `cited_files_checked` are 0. Each `cited_file_not_served` line names a link that stops working, and the owner decides whether that is acceptable. `computed` counts results of calculations, whose links answer 410 in a format that was not stored.

### Files with the names

Versions kept by `admin migrate-pins` or `admin backfill-cited-frames`, or built by an image without the named Parquet, have ids in place of names. Their JSON, Parquet and Excel files answer 503 (`file_pending`) until `admin write-names` has run. Run it on the serving image, with `--dry-run` first:

- after each of those two commands that writes a version;
- straight after the first deploy of an image that writes named files;
- at the switch, after `ai` reopens, and before the website reads `/v2` versions.

Two releases come before its first run. An `ai` that reads `files.frame` comes before the first image that writes named files. A website that serves a version's current CSV comes before the run wherever a snapshot share of a `/v2` version exists, because the CSV gets a new digest.

The run is done when it exits 0. Start a stopped run again. Each version left has a `datasets_names_unwritten` line:

- `names_unread`, `changed` and `failed`: run it again.
- `unreadable`: if the file is gone, build the version again with `POST /v2/datasets/{id}/versions` and the body `{"rebuild": "cv_..."}`. If the source gives other rows, or the file has other bytes, take it to the service owner. Do the same for a version that stays `names_unread`.

### Recipe migration to schema version 2

Every environment has moved its stored calculation recipes to schema version 2. This build stores no recipe. Images that serve `/api` refuse a version 1 row with `recipe_not_migrated` (503), since `infra` keeps `DATASETS_RECIPE_WRITE_FENCE` and `DATASETS_ANALYSIS_REFUSE_UNMIGRATED_RECIPES` on. Version 1 rows come back after `restore-recipes`, or after a rollback to an image that stores them as sent. Then sweep again:

1. Run `list-frame-references`, and keep the list to compare with one made after the sweep. Then do a dry run. `--runner-since` is when the environment's first revision with `POST /api/datasets/analysis` was created, with its UTC offset:

   ```sh
   maintain normalise-recipes,--runner-since=$RUNNER_SINCE,--dry-run
   ```

1. Settle each `settleable` row on a `datasets_recipe_normalise_skipped` line with the option its `settle` field names. `--accept` lets a row freeze, which stops further analysis on the cards that draw it, so ask their owner. `--allow-moved-periods` is needed when the summary counts `periods_moved`.

1. Run it without `--dry-run`, with the same options, at a quiet hour, since it locks the rows until it ends. Keep the `run_id`, which `restore-recipes` needs ([restore.md](restore.md)).

1. Run the job `$JOB_DATASETS_REFERENCE_GATE` until it exits 0. An `ai` release from before `/v2` also runs it when it deploys. Exit 1 names rows to sweep (`recipe_unmigrated`, `datasets_reference_gate_unswept`) or cards to settle with their owner (`artifact_missing`, `artifact_expired`, `recipe_frozen`). Exit 2 means that it could not finish. Its account can read both databases and the artefact buckets, and write to none of them.

The gate's accepted exceptions are in a text object in the pinned bucket, one `SPEC_ID@CONTENT_VERSION=DISPOSITION` a line. To change them, run `list-frame-references` with one `--accept=` for each, until it exits 0. Upload the list under a new name, and set its URI with its generation as `datasets_reference_gate_accepts_uri` in `infra`. The gate refuses an object that was rewritten.

**Re-key recipes that leave members out.** Run `rekey-left-out-recipes` once in each environment, dry run first, when every apis and worker instance hashes the left-out members. It exits 1 when it leaves a row, named on a `datasets_recipe_rekey_skipped` line. Keep each `run_id`. Before a rollback to an older image, run `restore-recipes,--run=$RUN_ID` for each, just before traffic moves, and re-key again after the roll forward.

## Database errors in the logs

A migration or task that Postgres refuses logs the SQLSTATE, the names of the table, column and constraint, and the step. It leaves out the message, because that can quote a row.

- **With a constraint name**, read its rule with `SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'NAME'`, and select the rows that break it.
- **With only a file and a SQLSTATE**, run a copy of the migration in `psql` between `BEGIN` and `ROLLBACK`, with `\set ON_ERROR_STOP on`, on a copy of the database, or on the instance while the services are closed. First replace `{{RUNTIME_DB_USER}}` and `{{WORKER_DB_USER}}` with the role names the job has in `DATASET_STORE_RUNTIME_DB_USER` and `DATASET_STORE_WORKER_DB_USER`, or in `PRESENTATION_STORE_RUNTIME_DB_USER`. `psql` prints row values, so paste its output nowhere.

The database server's log does quote rows. To silence it for a migration or conversion, patch the instance with `log_min_messages=fatal` and `log_min_error_statement=panic`, and put the old flags back afterwards. `gcloud sql instances patch --database-flags` replaces the whole list, so save the list first (`gcloud sql instances describe INSTANCE --format='json(settings.databaseFlags)'`) and pass every saved flag again. Check both values with `SHOW` in a new session. Apply nothing to `infra`'s `platform` stack in between, since Terraform puts the list back.

## Security checks and their tests

`tests/apis/v2/test_threats.py` and `tests/apis/v2/test_threats_live.py`, with the tests of each module, prove what the service does. Cloudflare, the load balancer and Google do the rest. Check these on the deployed address before a public address opens:

- **Model spend.** The ceiling and shares that are set, and what an answer costs at the provider's prices.
- **Pages of other sites.** `Origin` and preflight requests pass through Cloudflare unchanged, and `DFO_CORS_ORIGINS` lists the website's origins alone.
- **Caller addresses.** The load balancer refuses a request that did not come through Cloudflare, the Cloud Run URL refuses the public, and Cloudflare replaces a `CF-Connecting-IP` that a client sends.
- **Words of a component's author.** The assistant and the agent connector fence `title` and `text` before a model reads them.
- **Withdrawn figures.** Cloudflare drops its copies when a takedown sends their tags, old signed file links stop working, and the website's copies go.

## Access and variables

### Access to Google Cloud

A deploy signs in with a GitHub OIDC token through Workload Identity Federation and acts as the deployer account. There is no stored key. Two settings tie each environment to its branch (`dev` to `dev`, `production` to `main`, `v2` to `v2`), so that no other branch can deploy: the deployment-branch rule of the GitHub Environment, and the binding of the deployer account in `infra` (the `foundation` stack, and `infra/dfo-v2/deploy-identity` for v2).

The deployer needs `roles/run.developer`, `roles/artifactregistry.writer`, `roles/iam.serviceAccountUser`, `roles/run.invoker` on the apis service, `roles/iam.serviceAccountOpenIdTokenCreator` on itself, and the custom role `dfoApisDeployerQuiesce`, which lets it read the exit codes of jobs.

### Variables and secrets

Each GitHub Environment has all of these under the same names. `just handoff apis` in `infra` sets them on `dev`, and `just ENV=dfo-prod handoff apis` on `production`. Set `JOB_DATASETS_REFERENCE_GATE` by hand, from the Terraform output `datasets_reference_gate_job_name`.

| Name                                                     | What it is                                                                                                |
| -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `WIF_PROVIDER`, `WIF_SA`                                 | Secrets: the Workload Identity provider's full path, and the deployer account's address                   |
| `PROJECT_ID`, `REGION`, `AR_REPO`                        | The Google Cloud project, region and Artifact Registry repository                                         |
| `SERVICE_APIS`, `SERVICE_WORKER`                         | The Cloud Run services of the API and the datasets worker                                                 |
| `JOB_DATASETS_MIGRATE`, `JOB_PRESENTATION_MIGRATE`       | Apply the migrations of each store                                                                        |
| `JOB_DATASETS_MAINTENANCE`                               | Runs the `datasets-maintenance` tasks                                                                     |
| `JOB_ORIGIN_CATALOGUE`, `JOB_ORIGIN_CATALOGUE_CANDIDATE` | Build the origin catalogue: on a schedule, and for a deploy                                               |
| `JOB_GRAPH_RELEASE`, `JOB_SEARCH_CATALOGUE`              | Build the graph release and the search catalogue                                                          |
| `JOB_DATASETS_REFERENCE_GATE`                            | Optional. The [recipe gate](#recipe-migration-to-schema-version-2). Unset, a deploy leaves that job alone |

Images are `$REGION-docker.pkg.dev/$PROJECT_ID/$AR_REPO/dfo-apis:<full commit>`. The header `x-dfo-commit` of any answer names the commit that serves.

### Switch on API keys at /v2

`/v2` refuses every API key until `API_KEY_TAG_SECRETS` and `DFO_API_KEY_ISSUER_URL` are both set on the apis service. Switch them on in this order:

1. Deploy the apis image that checks keys, with both settings unset.
1. Deploy the website with `POST /api/internal/api-keys/introspect`. Set its `API_KEY_INTROSPECTION_ACCOUNTS` to the apis service's account, and `API_KEY_INTROSPECTION_AUDIENCE` to exactly the origin that `DFO_API_KEY_ISSUER_URL` will have, `https://` and the host alone.
1. Check that `API_KEY_TAG_SECRETS` will have the secrets that the website signs keys with, and that `DFO_CALLER_PRINCIPAL` is the same on the website, `ai` and the apis service. While that value differs, as during a rotation, every request relayed for a visitor answers 401.
1. Set both settings in one revision. One alone stops the service from starting.

The new revision logs `v2_api_key_checks` with `api_key_checks` `on`. Send one key to test it. A 503 `upstream_unavailable` means that the website gave no usable answer, and the warnings that start `The API key issuer` say why. A 401 `invalid_api_key` for a key the website accepts means that the secrets differ, or that the website has keys off. To switch off, remove both settings in one revision.

### Model spend

`DFO_SPEND_CEILING_USD` (10) is the most that `/v2` spends on models in a UTC day. Anonymous callers share 40% of it, and at most a sixth of that in a clock hour. Accounts and our services share the rest. Three fractions keep one caller from using it all, and `1` removes a limit:

| Setting                                  | Limits                                                                    | At the US$10 ceiling                                    |
| ---------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------- |
| `DFO_SPEND_CALLER_FRACTION` (0.1)        | An address, guest or account, of its share of the day                     | US$0.40 for an address or guest, US$0.60 for an account |
| `DFO_SPEND_MCP_ADDRESS_FRACTION` (0.5)   | An address that calls through the public MCP server, of the anonymous day | US$2.00                                                 |
| `DFO_SPEND_CALLER_HOURLY_FRACTION` (0.5) | An address or guest, of the anonymous hour                                | US$0.33                                                 |

- A caller over its limit gets 429 `allowance_exhausted` with cause `spend_caller_spent`, and everyone in a used-up share gets `spend_share_spent`. What needs no model is still served. `spend_share_nearly_spent` in the log says that a share passed 80%.
- A caller can pass its limit by its last answer. Answers in progress count at the most they can cost, which is much more with `SEARCH_BINDER` at `gemini` or `shadow` than at `jev`, so a caller that asks several questions at once can get 503 `model_unavailable` for some seconds.
- People behind one address share a limit, and so do the users of an assistant that calls the public MCP server. An IPv6 address counts by its /56 block.
- An account has one limit for the website, Studio and its API keys only when `DFO_CALLER_HMAC_KEY` equals the website's `CALLER_HMAC_KEY`.
- Our services have no limit when they name no visitor. The nightly evaluation counts as one only with its account under `publish`.
