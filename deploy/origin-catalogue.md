# Origin catalogue

The origin catalogue lists every provenance DFO can serve, with its variables and topics, from three places: DFO's own graph, base Data Commons, and the UN System Data Commons. A scheduled job builds it. The apis service and the datasets worker load it at startup, answer origin questions from memory, and are not ready without one.

The code is `dfo_data_tools.indexes.origin_catalogue`: `build/` is the job, `tables/` the contents and `serving/` the reads. The sources we admit, and what we exclude from each, are in `tables/data/registry.toml`, whose header explains every field. Changing them is a pull request to that file.

## Decisions

- **One build is one directory, published whole.** The job writes `format-<N>/versions/<build_id>/`, then moves `format-<N>/current.json` to it last. A refused or failed build publishes nothing, and the last good one keeps serving.
- **A format root per format.** An image reads and writes only the root of its own `CATALOGUE_FORMAT_VERSION`, so a rollback finds the catalogue its image last used.
- **The build's identity decides whether to build.** It hashes the registry, the newest import, the ISO week and the source bytes of the job's modules (`build/job_identity.py`). A registry edit, an import, a new week or any edit to those modules, a comment included, starts a build. The week is there because base Data Commons publishes no revision.
- **A UN outage delays nothing else.** When a UN read fails or is incomplete, the build carries the published build's UN tables whole, so no build has a partial UN table.
- **An excluded series stops being offered at the next deployment.** The service applies `series_exclusions` from its own image over any older build.
- **The member walk's table is optional.** A family it lacks is read live, so the job drops walk families, smallest first, to fit the build in the serving memory budget.

## When an alert fires

Two alert policies watch the scheduled job (`origin_catalogue.tf` in infra). Find the event in the job's log, then its section below.

| Alert | Event to look for |
| --- | --- |
| Build failed or publish stale | `origin_catalogue_job_refused`, `origin_catalogue_job_failed`, or `origin_catalogue_publish_stale` with its `reason` |
| The same policy, for a UN read that failed twice in 6 hours | `origin_catalogue_job_un_carried_forward` or `origin_catalogue_job_un_retry_failed`, whose `reason` names the fault |
| No heartbeat for 9,000 seconds | A refused or failed build logs no heartbeat, so look for the first row's events. If there are none, the job is not running: check Cloud Scheduler |

`origin_catalogue_job_noop` and `origin_catalogue_job_skipped` are normal. `skipped` has the reason `ingestion_lock_held` or `lease_held` while an import or another run is at work, and `import_not_successful` while the newest import is not a success. Nothing publishes until an import succeeds.

`origin_catalogue_publish_stale` has one of two reasons:

- `identity_unpublished`: the current identity has waited more than one 15-minute cycle. The job is refusing, failing or locked out.
- `published_build_age`: nothing has published since the week turned.

### The job refused

`origin_catalogue_job_refused` gives each refusal's `kind`, `subject` (the dcid at fault) and `detail`.

| Kind | What to do |
| --- | --- |
| `dfo_provenance_under_unreviewed_source` | DFO imports data from a source whose entry has no `exclusions`. Review the overlap and add them, as an empty list if none apply. |
| `dfo_provenance_without_source` | Fix the provenance's `source` arc in the import. |
| `provenance_without_url` | Correct the `url` arc upstream, or exclude the provenance. |
| `exclusion_not_held` | Correct the dcid of the exclusion, or remove it after an upstream rename. |
| `base_source_without_variables` | Check the entry's `country` and `scan_type`, and the source in the mixer. |
| `un_agency_root_group_missing` | Check the entry's `segment`, then whether the UN renamed the agency's tree. |
| `un_excluded_series_missing`, `un_excluded_series_unnamed` | Correct the series id, or remove the exclusion after an upstream rename. |
| `un_exclusion_provenance_not_held` | Correct the entry's `dfo_provenance`, or import that data first. |
| `un_carried_segment_mismatch`, `un_carried_agency_mismatch`, `un_carried_exclusions_mismatch` | The registry changed while the UN was not answering. Wait for the UN, or revert the edit. |
| `un_successor_not_served` | Wait for the UN to answer, or revert the supersession. |
| `un_successor_ambiguous`, `un_successor_not_held` | Check the supersession's prefix and delimiters against the agency's variable ids. |

The first refusal is built again on the next run. If the same refusals come back, the job holds the identity for six hours: it skips with the reason `identity_refused` and `retry_at`, and still exits 1. A new identity builds at once. **After a fix in the graph, delete `format-<N>/catalogue_refusal.json` to build now.**

### The job failed

`origin_catalogue_job_failed` gives the fault as its `error`. The next run builds again, and the published build keeps serving.

| Fault | What to do |
| --- | --- |
| A read of our mixer failed | Check the mixer. A later run clears it. |
| A UN read failed with no published build to carry forward | Wait for the UN to answer, as on a first build or a new format. |
| The registry is malformed | Fix the entry named in the error and deploy. |
| The import history is empty, or an observation's facet has no `TimeSeries` provenance | Fix the import. |
| A list of a source's provenances, or of every provenance, is over 5,000 nodes | Raise `MAX_SOURCE_SUBJECTS`. The build cannot read part of a list. |
| The build is over the memory budget even without the walk table | Raise `ORIGIN_CATALOGUE_MAX_RESIDENT_BYTES` and the memory of the services that load it. |
| The base tables ran out of time, or the tables break an invariant | Read the error. An invariant is a fault in the build's code. |

### The UN read failed

The job retries on every run, and the published build keeps its UN tables from the build named in `from_build`.

| Reason | What to do |
| --- | --- |
| A failed read, `un_node_omitted`, `un_topic_unanswered`, `un_topics_empty` | Read the node by hand. A later run usually clears it. |
| `un_enumeration_stalled`, `un_tables_inconsistent`, `un_variable_outside_agency`, `un_variable_without_series` | If it persists, report the node or variable to the UN team. |
| `un_read_refused` | The UN front door refuses this one request. Report the node and property named in the detail. |
| `un_variable_count_mismatch` | Our walk and the UN's own count differ. If it persists, compare the named group by hand. |

## Before an import or an exclusion

**An import that adds a DFO provenance under a registered base source** needs that source's `exclusions` merged first. Otherwise the job refuses, and nothing publishes until the registry is fixed.

**After excluding a series**, stored versions that hold it stay readable by id. Once the change is deployed:

1. Run `datasets-maintenance admin list-excluded-versions`. It writes nothing to a store.
2. Read the lines with `judgement: provenance_unknown` first, since their figures can be sound, and check each version in a `datasets_version_not_judged` line by hand.
3. Take down each version that must end, by the `version` on its line, or by `kept_as` where the line names one ([takedown](takedown.md)).

A misspelt id excludes nothing. The job warns with `origin_catalogue_excluded_series_not_held`.

## Deploys

There are two jobs with one configuration. Cloud Scheduler runs the scheduled one (`JOB_ORIGIN_CATALOGUE`) every 15 minutes. A deploy runs the candidate (`JOB_ORIGIN_CATALOGUE_CANDIDATE`) on the new image.

1. The deploy runs `build.verify` on the candidate. It passes when a build of the new image's format loads, however old, so a refusing job does not block a release.
2. If it fails, as on a first deploy or a new format, the deploy runs a full build on the candidate and verifies again. The build can take two hours and needs the UN to answer. A second failure stops the deploy before traffic moves.
3. The scheduled job moves to the new image after traffic does, so the serving root is refreshed until then.

To avoid the wait on a new format, publish a local build first.

## Run it locally

You need BigQuery credentials and network access to the mixer and the UN deployment.

```bash
export ORIGIN_CATALOGUE_BQ_CONNECTION=dev-fin-observatory.northamerica-northeast1.dfo_dev_dc_spanner_connection
export DATASETS_GRAPH_BASE_URL=https://dfo-dev-dc-datacommons-service-zms5lj4zhq-nn.a.run.app/core/api
uv run python -m dfo_data_tools.indexes.origin_catalogue.build.job --local-dir /tmp/origin-catalogue-local
```

Set `ORIGIN_CATALOGUE_URI=file:///tmp/origin-catalogue-local` to serve it. Add `--carry-un-from <build directory>` to take the UN tables from an existing build of any format and skip about 8,400 requests to the UN.

To seed a bucket, copy the format root's `versions/` first and `current.json` last.

## Settings

| Variable | Meaning |
| --- | --- |
| `ORIGIN_CATALOGUE_URI` | Required. `gs://` or `file://` root. |
| `ORIGIN_CATALOGUE_BQ_CONNECTION` | Required by the job. `project.location.connection_id`. |
| `DATASETS_GRAPH_BASE_URL` | Required by the job. Our mixer's API root, with `/core/api`. |
| `DATASETS_GRAPH_TOKEN` | Optional bearer token for the mixer. |
| `UN_GRAPH_BASE_URL` | The UN API root. The job, the apis service and the worker must have the same value. |
| `UN_SITE_BASE_URL` | The UN site root. Required only when `UN_GRAPH_BASE_URL` does not end in `/core/api`. |
| `ORIGIN_CATALOGUE_BASE_INDEX_URI` | The embeddings index base Data Commons resolves from. Move it when `catalog.yaml` in datacommonsorg/website does. A stale one costs live reads and gives no wrong answer. |
| `ORIGIN_CATALOGUE_MAX_RESIDENT_BYTES` | Memory budget, 384 MiB. Set the job and the services to the same value. |
| `ORIGIN_CATALOGUE_UN_SYSTEM_ENABLED` | `false` stops the services serving UN data. |
| `ORIGIN_CATALOGUE_RECHECK_SECONDS` | How often a service looks for a newer build, 300. |
| `ORIGIN_CATALOGUE_WARN_PAIR_STALE`, `ORIGIN_CATALOGUE_WARN_INDEX_DRIFT` | `false` drops that warning from responses. The log line stays. |
| `ORIGIN_CATALOGUE_BQ_PROJECT`, `ORIGIN_CATALOGUE_GRAPH_TIMEOUT_SECONDS`, `ORIGIN_CATALOGUE_CYCLE_SECONDS` | Overrides with working defaults. |
| `DFO_PUBLISH_DOCUMENTS` | Also publishes the Graph surface's documents. See the [Graph README](../src/dfo_apis/graph/README.md). |

## Warnings in responses

- `artifact_pair_stale`: the catalogue and the graph release come from different imports. It clears when the one behind rebuilds.
- `catalogue_index_drift`: the two disagree on a variable's definition. Rebuild the one behind.
- `origin_catalogue_stale`: the loaded build is over 14 days old, so the job has not published for at least a week. Read its log.
