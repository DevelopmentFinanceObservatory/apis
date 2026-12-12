# E9 Freshness without upstream reads

## Verdict

`fails`. Base Data Commons (`dc/base/*`) is read by 14% of production Studio cards and 8% of corpus cases with a measure. Nothing the release, the mixer or base Data Commons publishes tells the service that its data changed. DFO imports, the largest class, have no per-source revision in the release either, but the release builder can add one cheaply from data it already reads. As written, the design would either serve base data stale with no bound or keep today's head check in the data path. The smallest fix keeps upstream reads out of the request path. It adds a per-provenance revision part to the release for DFO. It marks base and UN datasets stale on a stated freshness window, with an hourly sweep of base refresh dates where a source states one.

## The claim

05 section 6 (c) (`05-target-contract.md:455`): "A stored, current version is served at once with no upstream read. The release job marks a dataset stale when newer data arrive." The stored-version budget is 0.1 to 0.3 s (`05-target-contract.md:459`, `06-target-architecture.md:340`).

06 section 6 Stale marking (`06-target-architecture.md:166`): "When graph-release flips the release, it compares the source revisions in the new release with those in the trace of every stored version and sets `stale_at` on datasets whose sources moved. [...] UN Data Commons data are outside the release (K-23), so the daily task marks datasets with UN sources stale. [...] Nothing reads upstream on a request to decide freshness."

07 step 4 ships the one-call data path at 5 to 8 engineer-weeks and lists what it deletes (`07-migration.md:88`, `121-127`).

## Method

Read these sources:
- the build path (`packages/dfo-data-tools/src/materialise`, `dc_sdmx`, `origin_catalogue`)
- the release builder and reader (`packages/dfo-data-tools/src/graph_release`)
- the head rule (`src/datasets_api/current.py`, `operations/head_check.py`, `config.py`)
- the store schema (`src/dataset_store/migrations`)
- `docs/dcp-api-usage.md`
- evidence A5, A6, A15 and A16
- the DCP stack in the infra clone.

Two scripts, run from `/home/user/apis`. Neither touches the network.

- `.venv/bin/python docs/design-review/experiments/freshness/count_sources.py` writes `sources.json`.
  - It classes every corpus case by the `origin` of each measure family under its `expect` (`corpus/families/*.yaml`).
  - It classes the 8 recorded mints in `tests/fixtures/download_mints/manifests.json` by provenance prefix.
  - It counts distinct provenance refs mentioned under `tests/`.
- `.venv/bin/python docs/design-review/experiments/freshness/refresh_dates.py` writes `refresh_dates.json`.
  - It reads the recorded origin catalogue build `tests/fixtures/origin_catalogue_eval/versions/20261012T084113Z-21663d22`.
  - It counts, by origin, the admitted provenances whose source entry states a `lastDataRefreshDate`.
  - From the recorded dev Spanner snapshot (`tests/fixtures/graph_release/raw_inputs/raw_inputs.json`), it counts imports with a version and facets naming an import.

No timings were measured. Every latency below is quoted from a named file.

## Results

### 1. Source classes a build reads

| Class | How a build fetches it | Corpus cases with a measure (401) | Production Studio cards (1,389, A15:161) |
| --- | --- | --- | --- |
| DFO imports (OECD DAC1, DAC2a, DAC2b, CRS, IMF WEO, World Bank IDS, ONE climate finance, ONE imputed multilateral sectors, UNFCCC BTR, IATI) | Mixer SDMX `DC/DF_OBS/1.0.0` over the DFO Spanner (`dc_sdmx/__init__.py:1-8`, `materialise/observation_rows.py:3-5`) | 359 (89.5%) | 922 (66%) |
| Base Data Commons (`dc/base/*`: WDI, World Bank datasets, UN_WHO, UN_SDG and others) | The same mixer SDMX, which forwards to public Data Commons on the request path (`docs/dcp-api-usage.md:137`, infra `infra/stacks/dcp/variables.tf:63`) | 32 (8.0%) | 198 (14%) |
| UN System Data Commons (`undata/*`) | Origin graph client, dated facet read from the UN deployment (`materialise/observation_rows.py:3-6`, `materialise/generation.py:2131`) | 20 (5.0%) | 253 (18%) |
| DFO rate tables (`ONEConversionTablesDAC`, `ONEConversionTablesIMF`) | Mixer SDMX `/availability` and `/data` (`materialise/rate_tables.py:1-24`, `recipe_bodies.py:93-118`) | Every converting definition | Not separable |
| Origin catalogue (admission, partial-period marks, which origins hold a variable) | In-process artefact with its own pointer, rebuilt on an ingestion or a new ISO week (`origin_catalogue/job.py:6-14`) | Every definition | Every card |
| Release views (code index, composites, coverage index for `latest`) | In-process, from the release parts (`graph_release/service.py:38-48`) | Every definition | Every card |
| Deployed code (recipe bodies, `DEPENDENCIES_SCHEMA`, donor membership, stated units) | In the image (`materialise/dependencies.py:85-104`) | Every definition | Every card |

No build reads an external SDMX provider directly. The only OECD, IMF and World Bank URLs in the code are documentation links (`code_index/declarations.py:1789-2021`).

Corpus counts: there are 671 cases, and 270 assert no measure. A case counts once for each origin it touches, so the 9 mixed cases appear in two or three rows.

The fixtures point the same way. 4 of 8 recorded mints read base first and 4 read DFO. Distinct provenance refs mentioned under `tests/` are 490 base, 224 DFO and 24 UN. These count mentions, not definitions.

### 2. What changes visibly when upstream data change

| Signal | DFO imports | Base Data Commons | UN System |
| --- | --- | --- | --- |
| Release id | Moves on any ingestion, any DC service restart, or any builder or declarations change (`graph_release/format.py:350-357`). Not per source | Not moved by base data | Not moved |
| Per-provenance part hashes | `series` and `edges` are written one file per provenance, each with a SHA-256 (`format.py:10-14`, `platform.py:161-170`, `PartRef.provenance` at `format.py:252`). `series` holds counts, first and last dates and year masks, not values (`reads.py:71-80`) | Not in the release: the platform parts copy Spanner only (`platform.py:1-4`) | Not in the release |
| Import revision | The `imports` part has `version` and `data_import_timestamp` per import, but `provenance` is always null (`platform.py:386-395`). In the dev snapshot, 4 of 14 imports have a version and 0 of 10 facets name an import | None | None |
| Ingestion identity | `import_execution_id` and `ingested_imports` in the manifest. These are import names, not provenances (`format.py:331-333`) | None | None |
| `lastDataRefreshDate` | On every admitted DFO provenance (9 of 9 in the 2026-10-12 catalogue). It sits in the Spanner `Edge` table, but the release copies only the `isPartOf` edges of provenances (`reads.py:118-123`) | Stated by 122 of 142 admitted provenances. Two of the three most used in the corpus state none: `WorldBankDatasets` and `UN_WHO`. 24 of 39 base family references in corpus cases name an undated provenance | Stated by 0 of 14 agencies |
| HTTP validators | None: no `ETag` or `Last-Modified`, and a conditional request gets a full 200 (`docs/dcp-api-usage.md:136`) | Same | Not recorded |
| Other | Day-granular: a same-day re-import does not move the date (`rate_tables.py:20-23`) | "The public base Data Commons graph publishes no revision" (`origin_catalogue/catalogue.py:933-934`, `1046-1047`). `dc_serving_revision` is the DC service's Cloud Run revision, so it moves on restart, not on data (`graph_release/serving_revision.py:1-7`) | Catalogue build plus UTC date stands in as the generation (A6 section 3) |

No code diffs two releases by source. The builder compares its own inputs to decide whether to build (`graph_release/job.py:9-13`). The gate diffs edges only to sample variables for the mixer check (`gate.py:576-598`). A per-provenance diff is computable from two manifests' `PartRef(provenance, sha256)` lists, but nothing does it.

### 3. How today's code decides freshness

The head rule is at `current.py:1-56` and `_judge_head` at `current.py:2196-2257`.

- **Inside the recheck window.** Within `head_recheck_seconds` (900, `config.py:526`) of the last confirmation, the head serves with no read. Measured at 0.02 to 0.10 s (`docs/dcp-api-usage.md:122-130`).
- **Past the window, maximum age.** A head older than `head_max_age_seconds` (86,400, `config.py:529`) rebuilds. A head keyed on an import digest uses 604,800 s instead (`config.py:535`). It rebuilds as soon as the bound release has another digest (`current.py:2040-2045`).
- **Past the window, otherwise.** The check is one `POST /v2/node` (`node_arcs_many`) that reads `lastDataRefreshDate` only (`facets.py:109`). It covers every source, rate table and declared-dataset member in the stored fingerprint (`dependencies.py:602-608`, `facets.py:1661-1700`).
  - UN refs go to the UN deployment. The rest go to the mixer, which forwards base refs to public Data Commons (`origin_catalogue/graph.py:1-8`).
  - The rest of the check is in memory: `latest` election, composite digests, catalogue horizons and recipe digests (`dependencies.py:550-676`).
  - A match writes `confirmed_at` in one Postgres transaction. A difference rebuilds.
  - An unknown date never differs (`dependencies.py:731-733`), so only the 24-hour age catches undated sources.
- **Cost per check.** One or two graph requests of a few kilobytes (estimate). The check itself has no recorded timing. The nearest recorded figures are "roughly half a second to a second" per mixer request (`docs/dcp-api-usage.md:136`), and a batched `/v2/node` takes 0.37 s for 10 members and 0.82 s for 44 (`:31`).
- **Frequency.** At most once per dataset per 15 minutes, on demand. A `GET` past the window serves the stored head for up to 14 days (`config.py:544`) and queues the check on the worker (`operations/head_check.py:1-15`).
- **State per dataset.** `subject_head` holds `content_version`, `confirmed_at`, `materialised_at`, `dependencies`, `materialisation_id` and family (migrations `0009`, `0027`, `0046`). Each run writes a `materialisation` row: code index stamp, catalogue build id, coverage stamp, graph generation and fingerprint (`version_store.py:1918-1938`).
- **What the trace records.**
  - `graph_revision` is the DC serving revision token.
  - `source_revisions` holds each live-read `lastDataRefreshDate`. Sources with no date are left out (`trace.py:240-243`, `finish.py:192-201`).
  - The fingerprint's `imported_data` digests the whole release's platform parts and code index (`views.py:317-342`). It is set only when DFO alone holds every member (`dependencies.py:304-330`).
  - No version records a release-carried per-source revision.

### 4. The stale-marking claim, by source class

| Class | Judgement | Detail |
| --- | --- | --- |
| DFO imports and rate tables | (b) | Part hashes are in the release and refresh dates are in Spanner. Neither is a per-source revision in the release, and versions do not record one. `imported_data` is too coarse: any of 14 imports moves every keyed head |
| Base Data Commons | (c) | No revision short of a live read. 62% of corpus base references are undated, so only age bounds them |
| UN System | (c) | As the design says. No agency states a refresh date |
| Origin catalogue | (b) | The build id and per-source horizons exist, and the fingerprint records `held_back` (`dependencies.py:26-32`). The design marks staleness only on release flip, so a catalogue flip needs its own join |
| Release views | (a) once DFO has (b) | Coverage comes from per-provenance `series` parts. Composite digests are already recorded |
| Deployed code | (b) | Recipe digests are recorded. A deploy needs a marking step, which the design omits |

Comparing release ids would mark every dataset stale on every DC restart, because the release id includes `dc_serving_revision` (`format.py:350-357`).

### 5. Smallest mechanism

1. **DFO (66% of cards, 89.5% of corpus).**
   - The release builder writes a JSON part, `source_revisions`. For each provenance it holds a SHA-256 over the provenance's `series` and `edges` part hashes and its `lastDataRefreshDate` and `importedSourceReleaseDate` arcs.
   - Those arcs come from one more statement in the same Spanner snapshot (like `PROVENANCE_EDGES_SQL`, `reads.py:120`).
   - To catch value-only corrections, add an optional per-series value digest column to `SERIES_SQL`, which already scans every observation. A new optional column needs no format change (`format.py:16-19`).
   - The build copies each source's revision into the trace and into a `version_source (version, source, revision)` table.
   - At flip, diff the old and new parts (tens of rows) and set `stale_at` by one join.
   - Keep a 7-day age mark for Spanner edits made without an import (`config.py:531-534`).
2. **Base (14%) and UN (18%).**
   - Treat both as the design treats UN.
   - An hourly task reads the refresh dates of all 142 admitted base provenances in one or two batched reads (about 0.4 to 0.8 s, estimate) and marks datasets whose base source moved.
   - Any dataset with a base or UN source is stale 24 hours after its newest build, which matches today's `head_max_age`.
   - Requests never read upstream. The cost is that the first request after the window builds (201 or 202) instead of answering in 0.1 to 0.3 s. Dated base sources can be up to an hour stale, against today's 15 minutes.
3. **Catalogue flips and deploys.** Run the same join on per-source horizons and on recipe digests.

Result: 66% of definitions by production card share are served from the release join. The other 32% are served within a 24-hour window, or 1 hour for dated base sources.

**Effect on step 4 (estimates).**
- The release part, value digest and gate tests take 1 to 1.5 weeks.
- `version_source` and the three marking joins take 0.5 to 1 week.
- The sweep and contract text take 0.5 week.
- Step 4 becomes 7 to 11 engineer-weeks.

The step 4 deletion list does not name the head check today. These can go:
- the head rule at `current.py:2029-2743` (about 715 lines)
- `operations/head_check.py` (334 lines)
- `doors/heads.py` (288 lines).

`materialise/dependencies.py` (770 lines) stays as the build's record of what it read, less `refreshed_dependencies` (about 130 lines).

## What changes in the design

**05, line 258.**
- Current: "`stale: true` means the release job has seen newer upstream data, so the next version request builds."
- Replacement: "`stale: true` means the next version request builds. A dataset is marked stale when a graph release or origin catalogue changes the revision of a source its newest version read, when a deploy changes a recipe it used, or when its newest version passes the window of a source that publishes no revision: 24 hours [A] for base Data Commons and UN System sources, 7 days [A] for DFO imports."

**05, line 455.**
- Current: "A stored, current version is served at once with no upstream read. The release job marks a dataset stale when newer data arrive."
- Replacement: "A stored version that is not stale is served at once with no upstream read. A release that brings newer DFO data marks the datasets that read it stale. Base Data Commons and UN sources publish no revision, so an hourly task marks a dataset stale when a base source's refresh date moves, and any dataset with such a source is stale 24 hours [A] after it was built."

**05, Version.**
- Current: "`trace` records graph revision, source revisions, window and its origin, elected facet per axis and conversions (I-58)."
- Replacement: "`trace` records the release, each source with its revision and how that revision was known (`release`, `refresh_date` or `age`), window and its origin, elected facet per axis and conversions (I-58)."

**06, line 166, first sentence.**
- Current: "When graph-release flips the release, it compares the source revisions in the new release with those in the trace of every stored version and sets `stale_at` on datasets whose sources moved."
- Replacement: "The release builder writes a `source_revisions` part with one revision per DFO provenance. When graph-release flips the release, it diffs that part against the previous release's and sets `stale_at` on datasets whose newest version read a provenance that moved, by a join on `version_source`. A flip that moves only the DC serving revision or the builder marks nothing."

**06, line 166, UN sentence.**
- Current: "UN Data Commons data are outside the release (K-23), so the daily task marks datasets with UN sources stale."
- Replacement: "Base Data Commons and UN System data are outside the release and publish no revision. An hourly task reads the refresh dates of admitted base provenances in one batched read and marks datasets whose base sources moved. Datasets with a base or UN source are marked stale 24 hours [A] after their newest build, and DFO datasets after 7 days [A] for Spanner edits made without an import. A catalogue flip marks datasets whose sources' horizon or admission moved, and a deploy marks datasets whose recipes changed."

**06, line 340.**
- Current: "A stale dataset builds instead."
- Replacement: "A stale dataset builds instead. A dataset with a base or UN source is stale 24 hours after its last build, so its first request after that builds."

**07 step 4.**
- Size "5 to 8" becomes "7 to 11".
- Ships adds: "The release builder's `source_revisions` part and per-series value digest, the `version_source` table, stale marking on release flip, catalogue flip and deploy, and the hourly base sweep."
- Deleted adds: "the head rule in `current.py` (about 715 lines), `operations/head_check.py` and `doors/heads.py`. `materialise/dependencies.py` stays as the trace's record of sources."
- Check that can fail adds: "On a recorded pair of releases, a change to one provenance marks only datasets that read it, and a flip that moves only the serving revision marks none."

## Limits

- Production shares come from Studio cards (A15:161), not from stored definitions. Owner ask 1, the registry export, would give the share per definition and per request.
- Refresh-date presence comes from one catalogue build (2026-10-12). Whether base Data Commons moves `lastDataRefreshDate` whenever its values change, and how often its data change, needs a 30-day log of base provenance dates.
- The dev Spanner snapshot is filtered and dated 2026-10-19. Whether production `ImportStatus` versions every import is unknown.
- Whether a DFO import can revise values without moving coverage or the refresh date is untested. Owner ask 2, two consecutive production manifests with their Spanner snapshots, would show whether the value digest is needed.
- The head check's latency was not measured. Cloud Logging `datasets.timings` lines with `phase=fingerprint` would give it.
- The name of the Spanner observation value column, which the value digest needs, was not checked.
