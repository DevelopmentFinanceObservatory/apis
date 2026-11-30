# Graph release (`graph_release`)

The graph release is one build of DFO's Data Commons graph and the DFO layer per import: the series summary, facets, edges, nodes and imports read from Spanner, plus the code-index blocks, declarations and base parties derived from them. The builder job, `python -m graph_release.job`, builds, gates and publishes a release after each import. Every serving process serves from it and fails at startup without `GRAPH_RELEASE_URI`.

## Layout

`GRAPH_RELEASE_URI` (`gs://` or `file://`) is the release root:

- `format-<FORMAT>/current.json`, the pointer: `{"release_id": ..., "hold": null}`, one per release format (`graph_release.format.FORMAT`). The job moves it last, conditional on the version it read, so it is the commit point.
- `manifests/<release_id>.json`, one per release, create-only. The release id hashes the part hashes, the import execution id, the DC serving revision and the format.
- `parts/<sha256>.arrow`, `.json` and `.json.gz`, named by content and shared between releases. The `code_index_blocks` part is a code index document `code_index.loader.parse_index` loads: the blocks and a stamp holding their counts and `content_hash`, with an empty `exported_at` and a null `coverage_build`. A serving process fills those two from the manifest, the `read_timestamp` and the release id, when it opens the index (`graph_release.views.release_code_indexes`). The part cannot hold them, since its bytes feed the release id, so an unchanged index keeps its part and its `content_hash` across releases.
- `lease.json`, the build lease, and `builder_state.json`: the last built inputs and the release they built, the last failed inputs, the last unavailable inputs and when. Ticks write the state file with and without the lease, so each write is conditional on the version it read and is applied again to a newer one, up to five times.

## What a tick does

Cloud Scheduler starts the job every 2 minutes. Each tick:

1. Reads the import key (`IngestionLock` and `IngestionHistory`) in one read-only snapshot, and exits unless the lock is free and the newest row is the newest success.
2. Reads the DC service's serving revisions through the Cloud Run Admin API, and exits until every one was created after the import completed. The ingestion workflow restarts the DC service after each import, and the mixer reads Spanner as of the last ingestion it saw at start.
3. Forms the inputs: the import's execution id, the serving revision, the format, a hash of the builder's source (`graph_release.job.BUILDER_MODULES`), the declarations hash. It exits when they equal the last built inputs and the pointer names the release they built, when they equal the last failed inputs, when the pointer is held, or when they ended unavailable less than 600 seconds ago (outcome `unavailable_backoff`, exit 0, logging the recorded `graph_release_unavailable` line again with `backoff: true`).
4. Takes `lease.json` until the 1800-second task timeout, counted from the run's start, would end the run, or exits (outcome `lease_held`). When the inputs equal the last unavailable inputs, of any age, the lease holder is retrying them, so the tick logs the recorded `graph_release_unavailable` line again with `backoff: true` before it exits.
5. Reads every input in one snapshot at the current time, and discards the build when the import key in it differs from step 1's.
6. Builds the parts, reads the base parties from the mixer, and runs the gate: the invariants, the DFO rebuild from the staged files, the serving views, the parts' size, the mixer differential, the blind spots, the SDMX counts. The serving views are the `CoverageIndex`, the code and measure indexes and the origin view, built from the staged files through `graph_release.views` and `graph_release.origin`, the functions a serving process opens a release with. A view that does not build is a finding, `coverage_view_refused`, `code_index_unloadable` or `origin_view_refused`, so every published release opens. Parts whose bytes sum past `GRAPH_RELEASE_MAX_PART_BYTES`, 1 GiB by default, are a finding, `release_over_size_ceiling`: a serving instance has 4 GiB and holds two releases' parts in memory, and the views of both, while it swaps, and today's parts are about 240 MB. The blind spots are the variables a member walk over the release may miss in a family the release holds, one of the five-tuples of its DFO variables (`graph_release.gate.check_blind_spots`). A `StatisticalVariable` the release's edges declare with no observation in its series, in such a family, is a finding, `release_family_blind_spot`: the origin catalogue leaves it out as the release does, so serving walks the release and misses it. A reverse read that stops at its ceiling is the same finding, since the gate then cannot see the whole family. A variable the mixer's reverse read finds for such a five-tuple that the release does not hold as a DFO variable is a notice, `release_family_shared_with_base`, which fails nothing. Serving walks the graph for a family whose catalogue row lists such a variable, which is correct, so a notice is wrong data only when the catalogue serving binds misses the variable too: a base variable added to Data Commons after the catalogue build that shares a release five-tuple. The gate does not read the catalogue, so `graph_release_published` carries the notices and the `blind_spots` report, and an alert on a non-zero `shared` count covers that case. An unobserved variable of no release five-tuple is counted in the same report and fails nothing. The check reads the mixer once per release five-tuple and once more per five-tuple whose read finds a variable outside the release.
7. Re-reads the serving revision and discards the build if it moved (`graph_release_discarded`, reason `serving_revision_moved`), before acting on any finding or unavailable read from step 6, so it records nothing. A dependency unavailable during step 6 ends the build and triggers the same re-read; an Admin API that cannot answer it adds its own entry to the unavailable line. A release id equal to the serving one records the inputs and publishes nothing. Otherwise it uploads the missing parts, writes the manifest and moves the pointer, then records the inputs as the last built. A failed write of that record logs `graph_release_state_write_failed` and leaves the outcome `published`; the next tick builds the same inputs, finds the release unchanged and records them. It prunes while still holding the lease, then releases it. A failed prune logs `graph_release_prune_failed` and a failed lease release a warning. Neither changes the tick's outcome.
8. After a publish, starts one execution of the search catalogue job `SEARCH_CATALOGUE_JOB_NAME` names, through the Cloud Run Admin API's `jobs.run`, and logs `graph_release_catalogue_started` with the operation name. The execution builds the catalogue of the release the pointer names. A failed start logs `graph_release_catalogue_trigger_failed` at `WARNING` with the job and the error, and leaves the outcome `published`, so the execution exits 0. Nothing retries it. The catalogue stays on the previous release until the next publish or deploy starts the job. With the variable unset the tick starts nothing.

Pruning keeps the ten newest manifests of this format, every manifest younger than 24 hours, the pointer's release and every manifest of another format, and deletes the parts none of them names. It deletes nothing when a manifest of this format does not parse or a manifest of another format lists parts it cannot read.

## Gate outcomes

A finding is deterministic: the same inputs fail the same way. The tick logs `graph_release_gate_failed` with the findings, records the inputs as the last failed build and exits 0. Later ticks skip those inputs (`graph_release_skipped`, reason `inputs_failed`) until the import, the serving revision, the builder or the declarations changes, or until `graph_release.hold retry` clears them.

An unavailable dependency (Spanner, the Admin API, the mixer, SDMX, the bucket, or the credentials any of them needs) logs `graph_release_unavailable` and exits 0. A base party the mixer answers with no node counts as the mixer unavailable, since every base party is in the base graph. Once the inputs are formed, the tick records them with the time and the unavailable entries. For the next 600 seconds, ticks with the same inputs build nothing, exit 0 and log the recorded `graph_release_unavailable` line again with `backoff: true`, so the line recurs every tick while the outage lasts. The first tick after that retries, and the ticks that overlap the retry build end `lease_held` and log the line again too, so the 15-minute alert window stays filled until the retry ends.

Any other exception ends the tick with `graph_release_heartbeat` at outcome `error`, naming the exception type, and a traceback, and exits non-zero. It records nothing, so the next tick builds again. That exception, the task timeout and an out-of-memory kill are the only ways a tick fails its Cloud Run execution. Findings and unavailable dependencies raise their alerts through their log lines.

## Deploys

Two jobs run the builder's one definition: the scheduled job, which Cloud Scheduler starts every 2 minutes, and an unscheduled candidate job with the same image, environment, service account and task timeout. A job writes only its own image's format. The deploy workflow (`.github/workflows/deploy.yml`) points the candidate job at the new image, then, before the datasets worker moves, runs `python -m graph_release.verify` as an execution of the candidate job with its args overridden. Verify opens the release the pointer names for the image's format through `ReleaseService`, builds the serving views and the origin view as a serving process does, and logs one `graph_release_verify` line. Its outcome and exit status are `opened` (0), `refused` (1, naming the exception), `no_uri` (2) or `no_pointer` (3, no release in this format, as after a `FORMAT` bump).

A failed verify runs one build execution of the candidate job on the new image, `python -m graph_release.job --wait-for-lease`, and then verifies again. A scheduled tick can hold the lease when the deploy's build starts. While it does, the build logs `graph_release_waiting` and runs the tick again every 30 seconds for up to 1830 seconds, one lease and one poll, so a dead holder's lease lapses within the wait. Each repeat reads everything afresh. Once the holder has published these inputs the build ends `inputs_built`, and once the lease is free it builds. The execution runs with `--task-timeout=3630s`, the wait plus one build, and the lease it takes lasts until then. A tick exits 0 on a gate finding, an unavailable dependency or a wait that ran out, so the second verify decides. A second failure stops the deploy with both services and the scheduled job on their current image.

The step runs on every deploy, since every serving process fails startup without a release it can open.

The scheduled job stays on the serving image, publishing the format the serving revisions read, until traffic moves. Right after the traffic move the deploy points it at the new image, after the scheduled search catalogue job, so the search catalogue run a publish starts runs the new image too. A deploy that stops before the traffic move leaves the scheduled job on the serving image. That update continues on error and the run then fails, and the next deploy's first step, `.github/scripts/deploy_reconcile.sh`, points the scheduled job at the serving image before anything else moves, as it does the scheduled origin catalogue and search catalogue jobs.

Both jobs share `lease.json` and `builder_state.json`, and the inputs a tick forms hold the format and the builder's source hash, which differ between the two images. A deploy whose candidate job builds, as on a format bump, therefore runs two more full builds than it needs, and neither publishes. The first scheduled tick on the previous image after the candidate's build finds the candidate's inputs recorded, builds its own, finds the release its pointer already names and records its inputs (`graph_release_unchanged`). After the traffic move, the first tick on the new image does the same against the candidate's release. A deploy whose verify passes runs no candidate build and no extra build.

The candidate job carries the same `SEARCH_CATALOGUE_JOB_NAME`, the scheduled search catalogue job. A candidate publish in the format the serving image reads, as when the new view code refused the served release, then starts the job that writes the root the serving image reads. A candidate publish in a new format starts a run on the previous image, which finds its own key unchanged and exits.

### A format bump

A changed part type, key, sort order or mask definition, a removed part, or a field a reader newly requires bumps `FORMAT`, and the new image reads and writes `format-<FORMAT>/current.json`. Verify then ends `no_pointer` on the first deploy, and the build execution publishes the first release of the new format. Revisions of the old image read the old pointer, which the scheduled job keeps moving on the old image until traffic moves; a deploy that stops before the traffic move leaves it there, so the old pointer keeps tracking imports. Once the scheduled job runs the new image the old pointer stops moving, and only an image rolled back by hand reads it. Manifests and parts of the old format share `manifests/` and `parts/` with the new ones. Pruning treats each format on its own: it keeps the old pointer's release and the `KEEP_RELEASES` newest old-format manifests, with the parts they name, as it does for the new format. An image keeps every manifest and part of a format newer than its own whole, so a job rolled back to the old image leaves the new format's releases for the new image to prune. A hold on the old pointer does not apply to the new one, so hold the new pointer with `graph_release.hold` from the new image.

## Hold and rollback

```bash
uv run python -m graph_release.hold set <release_id>
uv run python -m graph_release.hold clear
uv run python -m graph_release.hold retry
```

`set` points at a published release and holds it there; the job then exits at step 3 (`graph_release_skipped`, reason `held`) and logs no `graph_release_stale`. `clear` lifts the hold. The pointer then no longer names the release the last built inputs built, so the next tick rebuilds, finds that release's manifest, and moves the pointer back to it.

`retry` removes the last failed inputs from `builder_state.json`, so the next tick builds them again. Use it when a finding came from a fault that has since cleared. It logs `graph_release_retry` with the inputs it removed, or `null`.

All three act on `GRAPH_RELEASE_URI`, or on `--local-dir`, and refuse while a build holds the lease.

## Monitoring

Every tick logs `graph_release_heartbeat` last, with its `outcome`. `graph_release_stale` comes before it while the newest import of any status completed more than 1800 seconds ago and the serving release is not built from it, unless the pointer is held. A failed import never gets a release, so it raises the line until the next success.

`graph_release_published`, `graph_release_gate_failed` and a `graph_release_unavailable` from a build carry `phases`, which gives each of `reads`, `platform`, `dfo`, `gate` and `publish` that ran its wall time in seconds and the process's peak RSS in bytes when it ended.

A serving process (`graph_release.service.ReleaseService`) logs its own lines, with the event name in `event` beside `message`. `graph_release_recheck_failed`, at WARNING, comes from every recheck that keeps the served release because of an error: it carries `served_release_id`, `pointer_release_id` (null when the pointer could not be read), `exception_type`, `detail`, and `deterministic`, true for a `ReleaseFormatError` or a `ViewRefused`. A deterministic failure of the pointer's release also logs `graph_release_refused` at ERROR, once per release id, with `release_id`, `exception_type` and the `reason`. The process remembers that id and skips it while the pointer names it, downloading nothing and entering no swap guard; each skipped recheck logs `graph_release_recheck_failed` again with `skipped` true, so the line recurs every recheck for as long as the process serves a release other than the pointer's. Any other failure, such as an unreachable bucket, is retried at the next recheck. A pointer that moves to another release is loaded as usual. Each swap logs `graph_release_swapped` with `from_release_id`, `to_release_id`, `drain_seconds` (the wait to enter the swap guards, which on the Datasets surface and worker is the wait for every frame alive to finish), `build_seconds` (the view and origin build), and `rss_bytes` and `peak_rss_bytes` after the freed memory is handed back. `rss_bytes` is null off Linux. While the drain lasts, `graph_release_drain_slow` at WARNING comes every 30 seconds with `drain_seconds` so far, since a mint that waits at the closed gate for 30 seconds is refused with `MintBackpressure`.

The `infra` repository's `graph_release.tf` alerts on `graph_release_stale` or `graph_release_gate_failed` at once, on `graph_release_unavailable` logged for 15 minutes, on any failed execution, and on no heartbeat for 2100 seconds, the task timeout plus one tick. The failed-execution condition also covers a builder that has never logged a heartbeat, since an absence condition arms only once its metric has a sample. The heartbeat metric leaves out outcomes `error` and `lease_held`, so a tick that crashes on every run raises the no-heartbeat alert, and so does a build the task timeout or an out-of-memory kill ends on every run: it logs no heartbeat and keeps the lease, and the ticks that overlap it end `lease_held`. A healthy build lands its own heartbeat inside the 2100 seconds. `graph_release_enabled` in the dfo-infra env tfvars switches the Scheduler and both alert policies: false creates the Scheduler paused and the alerts disabled. Set it true once the deployed image carries `graph_release.job`.

## Running it locally

`--local-dir` publishes under a local directory, overriding `GRAPH_RELEASE_URI`. The run needs ADC with read access to the dev Spanner database, the Admin API's `run.services.get` and `run.revisions.get` on the DC service:

```bash
export GRAPH_RELEASE_SPANNER_PROJECT=dev-fin-observatory
export GRAPH_RELEASE_SPANNER_INSTANCE=dfo-dev-dc-instance
export GRAPH_RELEASE_SPANNER_DATABASE=dfo-dev-dc-db
export DATACOMMONS_SERVICE_NAME=projects/dev-fin-observatory/locations/northamerica-northeast1/services/dfo-dev-dc-datacommons-service
export DATASETS_GRAPH_BASE_URL=https://dfo-dev-dc-datacommons-service-zms5lj4zhq-nn.a.run.app/core/api
export DATASETS_SDMX_BASE_URL=$DATASETS_GRAPH_BASE_URL
uv run python -m graph_release.job --local-dir /tmp/graph-release-local
```

Point a local service's `GRAPH_RELEASE_URI` at `file:///tmp/graph-release-local` to load the release.

## Serving from a release

Every serving process, the apis service, the datasets worker and the search catalogue job among them, opens the pointer's release at startup with its serving views and its origin view, binds it to each request and operation, and swaps to a newer one in the background (`graph_release.service.get_release_service`). Without `GRAPH_RELEASE_URI` it raises `ReleaseUriMissingError`; with no release published there, or one whose views do not build, it fails startup too.

The serving views are the code index, the measure index and the coverage index (`code_index.shared.get_index`, `series_coverage.shared.get_coverage_service`). The coverage stamp and build id a request records are the release id. No coverage and code index compatibility check runs, since both come from one release. With no release bound, a code index or coverage read raises `ReleaseNotBound`.

The search catalogue job (`python -m search.catalogue.job`) keys its build on the release id. It reads the release pointer to decide whether anything changed, and opens and binds the served release for the whole build only when something did. A new release therefore gives a new catalogue key, and the builder starts the job after each publish (step 8). The deploy workflow runs it once on the new image with `--wait` before traffic moves, since the key also holds `DFO_BUILD_COMMIT`.

The origin view (`graph_release.origin`) gives the origin catalogue its DFO half: each DFO variable's arcs, and the DFO members of each family, joined to the base members of the loaded catalogue build (`origin_catalogue.catalogue.CatalogueSnapshot`). The catalogue build answers base variables, schema nodes, topics and the UN tables, and a DFO variable the release does not hold is read from the mixer. Loading a catalogue build also summarises its base variables' families. A StatVar member walk (`statvar_members.MemberEnumerator`) of a family whose every member is a DFO variable of the release reads the release's own graph reader, built with the origin view, in place of the mixer, and every other family is walked on the mixer; each cached member group keys on the release id, and a swap drops the replaced release's groups. With no release bound, a catalogue arc or family read, or a member walk, raises `ReleaseNotBound`.

## Rollback floor

Rolling back the apis service, the datasets worker or the search catalogue job to an older image needs the environment that image reads. An image older than `4be674b7d` cannot open a release. Images from `4be674b7d` read `GRAPH_RELEASE_COVERAGE`, and images from `7175fe98e` also read `GRAPH_RELEASE_ORIGIN`; each serves from the release only with its flags set to `1`. The `infra` repository therefore keeps `GRAPH_RELEASE_URI`, `GRAPH_RELEASE_COVERAGE=1` and `GRAPH_RELEASE_ORIGIN=1` set on all three, though the current image reads only `GRAPH_RELEASE_URI`. `4be674b7d` is the oldest image a rollback can reach.

A rollback outside the deploy workflow to an image of the previous format starts only if a release of that format was published, which holds only when the previous format's PR deployed on its own first. When two format bumps reach dev in one deploy, the earlier format has no pointer and that image fails at startup.

## Environment

- `GRAPH_RELEASE_URI`: required, `gs://` or `file://`, on the builder and every serving process.
- `GRAPH_RELEASE_SPANNER_PROJECT`, `GRAPH_RELEASE_SPANNER_INSTANCE`, `GRAPH_RELEASE_SPANNER_DATABASE`: required, the DC Spanner database.
- `DATACOMMONS_SERVICE_NAME`: required, the DC service as `projects/<p>/locations/<r>/services/<s>`.
- `DATASETS_GRAPH_BASE_URL`, `DATASETS_SDMX_BASE_URL`: required, our mixer's API root including `/core/api`. For a `*.run.app` host the builder mints an ID token from its Application Default Credentials, and its service account needs `roles/run.invoker` on the DC service.
- `SEARCH_CATALOGUE_JOB_NAME`: optional, the search catalogue job as `projects/<p>/locations/<r>/jobs/<j>`, which the builder starts after each publish. Unset or empty starts nothing. The builder's service account needs `run.jobs.run` on that job (`roles/run.invoker`).
