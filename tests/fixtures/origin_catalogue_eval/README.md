# Eval origin catalogue

A published origin catalogue build from the dev graph and the UN System Data Commons, for serving or scoring without GCP credentials. `tests/data_tools/indexes/origin_catalogue/serving/test_fixture.py` checks that it loads under the services' memory budget.

The recorded build is `20261012T084113Z-21663d22`, built at 2026-10-12T08:54Z in format 5 and carried to format 6 by adding an empty `partial_periods` to each `source_documentation.json` entry, with that file's checksum in `manifest.json`. It was carried to format 7 by adding an entry to `dataset_facts.json` and `source_documentation.json` for each of its 14 UN rows, holding the `source_url` and the publisher (United Nations) the UN deployment states for the agency, which states no other fact. `manifest.json` records both files' checksums and row counts and the tables' new `resident_bytes`. It was carried to format 8 by adding an empty `walk_arcs.parquet` and `walk_pages.parquet`, so it stores no walk page, with their checksums, row counts and `resident_bytes` in `manifest.json`. The dev graph's Provenance nodes stated no `partialObservationDate` until 2026-10-29, so the build holds none. The job ran locally against the dev graph into an empty directory, so it built its base tables and read every arc and every resolver-index subject afresh in 803 seconds; its UN tables are carried over from the dev build of 2026-10-08 rather than read again from the UN deployment.

The build ages. Once its `built_at` is more than 14 days old, every answer served from it carries the `origin_catalogue_stale` warning, and admissions drift from the dev graph and the UN deployment as imports change. Re-record it when either matters, and after a change to `dfo_data_tools.indexes.origin_catalogue.tables.schema.CATALOGUE_FORMAT_VERSION`.

## Re-record

Run the catalogue job against a local directory from the repository root, with the job's environment set (`ORIGIN_CATALOGUE_BQ_CONNECTION`, `DATASETS_GRAPH_BASE_URL`, `UN_GRAPH_BASE_URL` to read a UN deployment other than the default, and `DATASETS_GRAPH_TOKEN` where the graph needs it; see `dfo_data_tools.indexes.origin_catalogue.build.job`):

```sh
uv run python -m dfo_data_tools.indexes.origin_catalogue.build.job --local-dir /tmp/catalogue-eval
```

Into an empty directory the run takes about 22 minutes: 7.5 building the base tables, about 6 for the arc stage and 8 reading the UN deployment. A later run in the same ISO week, after an ingestion or a change to the job's code, carries the base tables, base arcs and absent subjects and takes about 2 minutes. The job logs `origin_catalogue_job_published` when it has written a build under the format root, `dfo_data_tools.indexes.origin_catalogue.tables.schema.FORMAT_ROOT`. This directory holds that root's contents. Copy the published build here:

```sh
uv run python scripts/record_origin_catalogue_fixture.py --eval-from /tmp/catalogue-eval
```

The script loads the build with the services' loader and memory budget, then replaces `current.json` and `versions/` with the pointer and the build directory it names, leaving the job's lease and state files behind.

## Read it

The loader reads `<ORIGIN_CATALOGUE_URI>/<FORMAT_ROOT>/`. `scripts/stage_origin_catalogue_fixture.py` links this directory into a root under that name and prints the URI to set:

```sh
export ORIGIN_CATALOGUE_URI="$(uv run python scripts/stage_origin_catalogue_fixture.py tests/fixtures/origin_catalogue_eval /tmp/catalogue-eval-root)"
```
