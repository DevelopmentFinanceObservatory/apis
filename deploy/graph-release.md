# Graph release

A graph release is one immutable build of DFO's Data Commons graph, made after each import: the series, facets, edges, nodes and imports read from Spanner, and the code index, coverage and entity records derived from them. Every serving process answers from the release it has loaded, and fails at startup without one it can open.

The code is `dfo_data_tools.release`: `jobs/` has the builder, the gate, the deploy check and the hold command, `parts/` the contents and `serving/` the reads.

## Decisions

- **The pointer is the commit point.** The job writes the parts and the manifest under `GRAPH_RELEASE_URI`, then moves `format-<FORMAT>/current.json` to the release last. A failed build publishes nothing, and the last release keeps serving.
- **A pointer per format.** An image reads and writes only the pointer of its own `FORMAT` (`release/format.py`, which says what needs a new one), so a rollback finds the release its image last used.
- **The inputs decide whether to build.** They are the import, the serving revision of the Data Commons service, the format, the source of `BUILDER_MODULES` and the declarations. An edit to those modules, a comment included, starts a build.
- **A build waits for the Data Commons service to restart after the import.** The mixer reads Spanner as of the last import it saw at start, so an older revision would disagree with the release.
- **A finding and an outage exit 0.** Each has an alert on its log line. Only an exception the job does not classify, the task timeout or an out-of-memory kill fails the execution.
- **The series rows are stored per import and serving revision.** That read takes most of a build, so a later build of the same import reuses them from `series-cache/`.
- **A release has a size limit.** A serving instance has two releases in memory while it swaps. `GRAPH_RELEASE_MAX_PART_BYTES` sets the limit, 1 GiB by default.

## When an alert fires

The policies are in `graph_release.tf` in infra, and `graph_release_enabled` there switches them and the schedule together. Cloud Scheduler starts a run every 10 minutes, and the alert windows depend on that interval, so change both together. Start with the `outcome` on the job's latest `graph_release_heartbeat` lines.

| Alert | What to read |
| --- | --- |
| Stale: the newest import finished over 30 minutes ago and is not served | `graph_release_stale`. With `failed: true` the import itself failed, and the line stays until one succeeds. Otherwise read the outcomes below. |
| Blocked by a gate finding | `graph_release_gate_failed`, then [Gate outcomes](#gate-outcomes) |
| Ended unavailable twice in 105 minutes | `graph_release_unavailable`, whose entries name the `dependency` (`mixer`, `sdmx`, `bucket`, `admin_api` or `spanner`) |
| Catalogue trigger failed | `graph_release_catalogue_trigger_failed`. The release serves, but nothing retries the search catalogue. Execute `JOB_SEARCH_CATALOGUE` by hand once the error is fixed. |
| Execution failed | The traceback before the heartbeat with outcome `error`. With no heartbeat, the task timed out or ran out of memory. |
| No heartbeat for 2,700 seconds | The alert leaves out `error` and `lease_held`, so either every build is killed or fails, or Cloud Scheduler has stopped |
| Not up to date for 6 hours | The outcomes below. A forgotten hold shows only here. |
| Release refused, or recheck failing for 10 minutes | [A service refuses the release](#a-service-refuses-the-release) |
| Memory above 80% on the apis service or the worker | The next swap can kill the instance. Compare `peak_rss_bytes` on `graph_release_swapped` with the service's memory. |
| Published with blind spots | [Blind spots](#blind-spots) |

| Outcome | Meaning |
| --- | --- |
| `published`, `release_unchanged`, `inputs_built` | Up to date |
| `no_import`, `ingestion_lock_held`, `import_not_successful` | No import is ready. An import that died can leave its lock. |
| `serving_revision_before_import` | The Data Commons service has not restarted since the import. The import workflow restarts it, so if this lasts, restart it by hand. |
| `gate_failed`, `inputs_failed` | A finding, and the later runs that skip the same inputs |
| `unavailable`, `unavailable_backoff` | A dependency did not answer, and the later runs that wait 10 minutes before a retry |
| `lease_held` | Another run is building |
| `held` | A person has held the pointer |
| `import_moved`, `serving_revision_moved`, `pointer_moved` | The build was discarded because something changed under it. The next run builds again. |

### Gate outcomes

An unavailable dependency clears by itself. A finding does not: the same inputs fail the same way, so the job skips them until the import, the serving revision, the builder's code or the declarations change. The previous release keeps serving.

`graph_release_gate_failed` gives each finding's `code`, with examples of the rows or ids at fault.

| Code | What to do |
| --- | --- |
| `mixer_arc_mismatch`, `sdmx_count_mismatch` | The release and the live graph differ. If someone edited Spanner outside an import, see [below](#after-an-edit-to-spanner-outside-an-import). |
| `release_family_blind_spot` | A DFO variable has no observations in a family the release has, or the family is too large to check. Correct the import, or raise the ceiling in `jobs/gate.py`. |
| `release_over_size_ceiling` | Find what grew. Raise the limit only together with the memory of the services. |
| `coverage_view_refused`, `code_index_unloadable`, `entities_refused`, `origin_view_refused`, `source_revisions_refused` | A service could not open this release. Read the detail, then fix the import or the code. |
| Any other | Read the detail and correct the import or the declarations. |

If the cause has cleared with the inputs unchanged, run `hold retry` ([Hold and roll back](#hold-and-roll-back)).

### After an edit to Spanner outside an import

Builds keep using the stored series rows, and the gate can refuse the release. Restart the Data Commons service, or delete the stored rows:

```bash
gcloud storage rm "<GRAPH_RELEASE_URI>/series-cache/**"
```

Deleting them starts no build. If the finding came from the stored rows, run `hold retry` afterwards.

### A service refuses the release

`graph_release_refused` means this image cannot open the release the pointer names. Running instances keep the previous one, but a new instance fails to start. Hold the pointer at the line's `served_release_id`, then fix the cause.

`graph_release_recheck_failed` with `deterministic: false` is a failed read, usually of the bucket, and is tried again at the next recheck.

`graph_release_drain_slow` is a swap waiting for running dataset work to finish. New builds wait too, and are refused after 30 seconds.

The other warnings need no action, since the next run or recheck tries again: `graph_release_prune_failed`, `graph_release_state_write_failed`, `graph_release_series_cache`, `graph_release_refresh_timed_out` and `graph_release_recheck_unstarted`. If pruning fails on every run, look for a manifest that does not parse.

### Blind spots

`blind_spots.shared` on `graph_release_published` counts variables outside the release that share a family with its variables. This is wrong data only when the origin catalogue also lacks the variable, as when base Data Commons added it after the catalogue's last build. Check that the catalogue lists it, or let the catalogue rebuild.

## Hold and roll back

Run these as an execution of the job, or locally with `GRAPH_RELEASE_URI` set:

```bash
gcloud run jobs execute "$JOB_GRAPH_RELEASE" --region="$REGION" --project="$PROJECT_ID" --wait \
  --args=-m,dfo_data_tools.release.jobs.hold,set,<release_id>
```

- `set,<release_id>` points at a published release and keeps it there. **While it is held, no import reaches serving**, and no stale line is logged. Use it to roll back to an older release.
- `clear` lifts the hold. The next run builds from the newest inputs.
- `retry` forgets the last failed inputs, so the next run builds them again.

Each exits 1 and writes nothing while a build has the lease. `gcloud storage cat <GRAPH_RELEASE_URI>/lease.json` shows `expires_at` in Unix seconds, and a lease past it is free.

Pruning keeps the ten newest releases of each format, any under 24 hours old and the one a pointer names, so you can hold only one of those. A hold applies to one format: to hold the pointer of a new format, run the command on the new image. With warm startup on, first read [Warm startup](../src/dfo_apis/graph/README.md#warm-startup).

A hold counts as a newer release for the datasets built from it, so a hold on an older release can mark them stale.

## Deploys

1. After the origin catalogue check, the deploy points the job at the new image and runs `dfo_data_tools.release.jobs.verify`. It opens the release as a service does, and checks that it was built from this image's builder code and declarations.
2. If that fails, the deploy runs one build with `--wait-for-lease`, which waits up to 1,830 seconds for a running build, then verifies again. A second failure stops the deploy before traffic moves.
3. A deploy that stops before the traffic move points the job back at the serving image, so the release that image reads keeps moving.

| Exit | Outcome on `graph_release_verify` | After the second verify |
| --- | --- | --- |
| 0 | `opened` | The deploy goes on. With a held pointer it opens even when the inputs differ. |
| 1 | `refused` | Fix what `error` and `detail` name. A hold helps only when the line has an `override`. |
| 2 | `no_uri` | Set `GRAPH_RELEASE_URI`. |
| 3 | `no_pointer` | No release of this format was published. Read the build's log. |
| 4 | `stale_inputs` | The build published nothing from this image's inputs: a finding, an outage or a wait that ran out. Read its log. |

**To deploy anyway on the current release**, run the command in the line's `override` field, deploy again, and run `hold clear` once the cause is fixed. Until then, anything the new image declares is missing from the release. For example, without `subject_axis` Search answers "GDP of every donor" with every country.

### A new format

The first verify ends `no_pointer` and the deploy builds the first release of the new format. The old pointer stops moving once traffic has moved. If two new formats reach an environment in one deploy, the first is never published, and an image that reads it cannot start.

### Rollback floor

- An image older than `4be674b7d` cannot open a release.
- Images from `4be674b7d` serve from the release only with `GRAPH_RELEASE_COVERAGE=1`, and images from `7175fe98e` also need `GRAPH_RELEASE_ORIGIN=1`. Infra keeps both set on the apis service, the datasets worker and the search catalogue job. The current image reads neither.
- **Before rolling the apis service back to an image without `GET /internal/refresh`**, set `apis_refresh_probe` to false in infra's apis stack and apply it. Otherwise the liveness probe gets a 404 and Cloud Run keeps restarting the instances.

## Run it locally

You need Google credentials that can read the dev Spanner database and have `run.services.get` and `run.revisions.get` on the Data Commons service.

```bash
export GRAPH_RELEASE_SPANNER_PROJECT=dev-fin-observatory
export GRAPH_RELEASE_SPANNER_INSTANCE=dfo-dev-dc-instance
export GRAPH_RELEASE_SPANNER_DATABASE=dfo-dev-dc-db
export DATACOMMONS_SERVICE_NAME=projects/dev-fin-observatory/locations/northamerica-northeast1/services/dfo-dev-dc-datacommons-service
export DATASETS_GRAPH_BASE_URL=https://dfo-dev-dc-datacommons-service-zms5lj4zhq-nn.a.run.app/core/api
export DATASETS_SDMX_BASE_URL=$DATASETS_GRAPH_BASE_URL
uv run python -m dfo_data_tools.release.jobs.job --local-dir /tmp/graph-release-local
```

Set `GRAPH_RELEASE_URI=file:///tmp/graph-release-local` to serve it.

## Settings

Every serving process reads `GRAPH_RELEASE_URI`. The builder reads all of these.

| Variable | Meaning |
| --- | --- |
| `GRAPH_RELEASE_URI` | Required. `gs://` or `file://` root. |
| `GRAPH_RELEASE_SPANNER_PROJECT`, `GRAPH_RELEASE_SPANNER_INSTANCE`, `GRAPH_RELEASE_SPANNER_DATABASE` | Required. The Data Commons Spanner database. |
| `DATACOMMONS_SERVICE_NAME` | Required. `projects/<p>/locations/<r>/services/<s>`. |
| `DATASETS_GRAPH_BASE_URL`, `DATASETS_SDMX_BASE_URL` | Required. Our mixer's API root, with `/core/api`. On a `*.run.app` host the builder's account needs `roles/run.invoker`. |
| `GRAPH_RELEASE_WITHHOLD_DATASETS` | Opt-in datasets to leave out, comma-separated, each by its declared id or label (`IATI`). Use it while an environment's graph lacks the dataset. The run fails on any other name, and on a dataset that another declaration needs. |
| `GRAPH_RELEASE_SOURCE_REVISIONS` | `true` adds a fingerprint of each source's observations, so a stored version goes stale only when its source changed. Off by default. |
| `GRAPH_RELEASE_MAX_PART_BYTES` | The size limit. |
| `SEARCH_CATALOGUE_JOB_NAME` | `projects/<p>/locations/<r>/jobs/<j>`, the search catalogue job to start after each publish. Empty starts nothing. The builder's account needs `roles/run.invoker` on it. |
| `DFO_PUBLISH_DOCUMENTS` | Also publishes the Graph surface's documents. See the [Graph README](../src/dfo_apis/graph/README.md#warm-startup). |
