# Search catalogue

The search catalogue tells a new visitor what DFO has and how to ask for it. It is a set of counts (indicators, datasets, publishers, countries and aid) and the example sentences from `src/search/catalogue/examples.toml` that the search engine answered correctly. A Cloud Run job builds it, and the apis service serves it at `GET /internal/search/catalogue`.

The code is `src/search/catalogue/`: `job.py` is the build, `check.py` decides whether an example passes, `counts.py` counts and `service.py` serves. To change the examples, edit `examples.toml`, whose header explains its fields.

## Decisions

- **The job runs the engine in its own process.** It uses the apis image, so it checks each example with the engine that users reach. It tries each example at its default place, and at Tuvalu and Georgia where the variable has data there.
- **A format root per pair of formats.** An image reads and writes only `format-<N>-graph-<G>/` under `SEARCH_CATALOGUE_URI`, where `N` is the catalogue's format and `G` the graph release's. A deploy that changes either builds into an empty root, and the old root still serves a rollback.
- **`current.json` is the commit point.** The job moves it last, so a refused or failed run leaves the last build serving.
- **The key decides whether to build.** It covers the origin catalogue build, the graph release, the image's commit and `examples.toml`. With the key already published, the run ends in seconds.
- **Search works without a catalogue.** Only the catalogue's route answers 503 until a build loads.
- **No schedule is needed.** The graph release job starts a run after each publish, and each deploy starts one. `search_catalogue_tick` in infra adds a run every 15 minutes, and is off in every environment.

## When an alert fires

The policies are in `search_catalogue.tf` in infra.

| Alert | Event to look for in the job's log |
| --- | --- |
| Build failed or refused | `search_catalogue_job_failed` or `search_catalogue_job_refused`. With neither, the run crashed, timed out or ran out of memory. |
| Dropped an example | `search_catalogue_line_dropped`. The build can still publish. |
| Job not running | Only with the schedule on. No run has exited 0 for an hour. |

Once the cause is fixed, run the job by hand. Otherwise it waits for the next publish or deploy:

```bash
gcloud run jobs execute "$JOB_SEARCH_CATALOGUE" --region="$REGION" --project="$PROJECT_ID" --wait
```

### The job failed

`search_catalogue_job_failed` gives the fault as its `error`. A failure records no refusal, so the next run builds again.

| Fault | What to do |
| --- | --- |
| A `reason`, with no graph release to bind | `GRAPH_RELEASE_URI` is unset, no release of this image's format is published, or it does not open. See [graph release](graph-release.md). This is expected when a run starts just before the first release of a new format. |
| `failures`, for checks that failed twice in the engine | The engine, Gemini or the graph did not answer. One such check fails the run. Run it again once the service has recovered. |
| The origin catalogue, `examples.toml` or a graph read | Fix what the error names. |

### The job refused

Fewer than five examples passed. Read the `search_catalogue_line_dropped` lines of the same run.

The job then skips this key for six hours, logs `search_catalogue_job_still_refused` and exits 0, so the alert fires once in that time. A new key builds at once. **To build the same key now, delete `refused.json` from the format root.**

### An example was dropped

`search_catalogue_line_dropped` gives the `example_id`, its `stat_var` and a `reason`.

| Reason | What to do |
| --- | --- |
| `no_presence_source` | Neither the release nor the origin catalogue has the variable. Correct the `stat_var`, or restore its data. |
| `default_place_without_data` | Choose another default place. |
| `role_required`, `role_without_coverage` | Correct the example's role, which is `donor` or `recipient` for a variable with aid flows. |
| `check_failed` | The engine no longer answers the sentence. Each failed run has a `reason`, such as `scope_mismatch` for another place or direction, or `departed` with the codes of what the answer changed. Fix the engine or reword the example. |

### Other lines

`search_catalogue_job_heartbeat` ends every run that exits 0 and names the published build and its age. On the service, `search_catalogue_loaded` names the build it serves, with its counts.

These are normal: `search_catalogue_job_noop`, `_published`, `_pruned`, `_waiting` and `_lost_publish_race`. `search_catalogue_job_skipped` is normal with the reason `superseded` or `settled_while_waiting`, since a later run or the one it waited for did the work.

At `WARNING`, `search_catalogue_job_skipped` means the run built nothing and exited 0. With `lease_wait_exhausted`, another run had the lease for the whole wait of 615 seconds. With `lease_lost`, the build took longer than its 600-second lease. Run the job again. If `lease_lost` returns, find what made the build slow.

## Deploys

1. Once the origin catalogue is ready, the deploy points the job at the new image, and runs it after the graph release is ready.
2. If all three artefacts passed their first check, the new revision starts while the build runs, and can serve the old examples until its next recheck. Otherwise the deploy waits for the build and stops if no build loads, since a revision without a catalogue would answer 503.
3. Before traffic moves, the deploy runs `python -m search.catalogue.verify`, which decides. The build's own exit status stops nothing, so after a failed build a deploy at the same formats passes on an earlier build of the same release.
4. A deploy that stops before the traffic move points the job back at the serving image.

| Exit | Outcome on `search_catalogue_verify` | What to do |
| --- | --- | --- |
| 0 | `opened` | |
| 1 | `refused` | The published build does not load. Read `detail`. |
| 2 | `no_uri` | Set `SEARCH_CATALOGUE_URI`. |
| 3 | `no_pointer` | Nothing is published in this image's root. Read the build's log. |
| 4 | `release_mismatch` | A newer graph release was published. The deploy runs the job and the check again, twice at most. |
| 5 | `no_release` | The graph release cannot be read. |

A new format has no earlier build to fall back on, so an outage of the engine or the graph blocks that deploy until a build passes.

An execution of the old image that starts just after the deploy's run can publish the old commit's build over the new one. It serves until the next run. To replace it at once, run the job by hand.

Nothing deletes an old format root. Remove it by hand once no revision that reads it can serve.

## Run it locally

You need a Gemini key, network access to the graph, and a built [origin catalogue](origin-catalogue.md#run-it-locally).

```bash
export SEARCH_CATALOGUE_URI=file:///tmp/search-catalogue-local
export ORIGIN_CATALOGUE_URI=file:///tmp/origin-catalogue-local
export GRAPH_RELEASE_URI=gs://dfo-dev-graph-release-dev-fin-observatory/
export RESOLVEKIT_CACHE_DIR=/tmp/resolvekit-cache
export GEMINI_API_KEY=... SEARCH_GRAPH_TOKEN=...
uv run python -m search.catalogue.job
```

Set the same `SEARCH_CATALOGUE_URI` on a local apis service to serve the build.

## Settings

| Variable | Meaning |
| --- | --- |
| `SEARCH_CATALOGUE_URI` | `gs://` or `file://` root. The job requires it. Without it the service's route answers 503. |
| `ORIGIN_CATALOGUE_URI`, `GRAPH_RELEASE_URI` | Required. What the job counts from and the engine reads. |
| `SEARCH_CATALOGUE_MAX_CONCURRENCY` | Most engine calls at once, 4. |
| `SEARCH_CATALOGUE_RECHECK_SECONDS` | How often the service looks for a newer build, 300. |
| `GEMINI_API_KEY`, `SEARCH_GRAPH_BASE`, `SEARCH_GRAPH_TOKEN`, `SEARCH_ENGINE_MODEL`, `UN_GRAPH_BASE_URL` | The engine's settings. Give the job the apis service's values, so it checks the engine that users reach. The job can have a Gemini key of its own, which separates the spend. |
