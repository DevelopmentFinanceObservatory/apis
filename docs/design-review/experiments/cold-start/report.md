# E7 Cold start

## Verdict

**Holds with a change.**
- Import plus app construction measured 7.0 s offline here, about 10.5 s on the 1 vCPU Cloud Run instance. That is under the 20 s fail line, so warm-before-ready is not ruled out.
- The 10 s p50 target is not supported. Import, a production-size release open and the lifespan already measure about 12 s offline, before any download, catalogue decode or database connection.
- The 61 to 90 s figure is a code comment with no recorded method (`src/graph_api/config.py:74-77`). The code I could run or read explains about 23 to 47 s of it.

## The claim

06 section 11 (g), risk 1, and 07 section 4 "Warm before ready": a dev instance takes 61 to 90 s to start. The design builds the release, Graph schema, usage documents and UN terms before `/readyz` and targets 10 s p50 / 20 s p95. A18 section 2g estimates 6 to 25 s.

## Method

- Medians of 3 or more runs on a shared 4-core machine (load average 1 to 7). No source edited. Warm bytecode, as the image has (`Dockerfile:24`).
- `import_cost.py` runs `-X importtime`. `startup_stages.py` times `create_app()` and the composed lifespan by wrapping functions at run time. It binds the test suite's 3.5 MB fixture release and a fake catalogue, and no-ops the Gemini key check.
- `release_scale.py` repeats the fixture `series` part K times (synthetic) to see how the release view build scales.
- Cold bytecode: a scratch copy of `src` and `packages/*/src` with `__pycache__` cleared.
- Rerun: `cd .../cold-start`, then `SEARCH_GRAPH_BASE=https://graph.offline.invalid DFO_PUBLIC_SITE_URL=https://site.example python import_cost.py OUT 3 dfo_apis.app`, `python startup_stages.py OUT.json graph,skills`, `python release_scale.py 1 16 64 128`.

## Results

### Entry point and construction

- The image runs `uvicorn --factory dfo_apis.app:create_app`, one process (`Dockerfile:120`). The infra defaults mount all five surfaces.
- Construction does real work. `search_surface` loads the origin catalogue and the graph release on two threads and builds the schema documents (`src/search/engine/app.py:1303`, `:1400-1406`).
- Surface lifespans are entered serially (`packages/dfo-data-tools/src/dfo_platform/app.py:840-843`). The heap freeze follows (`:845`).
- Uvicorn 0.55.0 runs lifespan startup before it binds the socket (`uvicorn/server.py:115-116`, `:154`). The apis service uses Cloud Run's default TCP probe (no `startup_http_probe` in the apis stack). So today's probe already passes only after lifespan. There is no `/readyz` or `/livez` in `src`.

### Import cost (measured)

| Import | `-X importtime` total, 3 runs | Wall, median |
|---|---|---|
| `dfo_apis.app` alone (Search only) | 2.28, 2.33, 1.88 s | 2.65 s |
| plus the four gated surfaces | 3.10, 2.92, 3.04 s | 3.51 s |
| six stage runs, five surfaces | 2.89 to 3.95 s (median 2.98) | |
| project bytecode cold (copy), Search only | 3.42, 3.34 s against 1.96 s warm | |

- Cold bytecode would add about 1.4 s. The image compiles bytecode, so it does not apply.
- Pinning the run to one core changed nothing (2.91 s against 3.05 s), because import is single-threaded.
- Self time for five surfaces: 1.9 s project, 1.0 s third-party and standard library.
- The top 20 per group, rolled up to outermost imports, are in `import_rollup_five_surfaces.csv`. The per-module sorted tables are `import_table_*.csv`.

Top third-party by cumulative time:

| Library | ms |
|---|---|
| fastapi | 228 |
| google (auth, oauth2) | 208 |
| cryptography | 103 |
| typesafe_sdk | 100 |
| pyarrow | 98 |
| resolvekit | 72 |
| openpyxl | 69 |
| pydantic | 65 |
| requests | 48 |
| httpx | 46 |
| numpy | 44 |
| jsonschema | 43 |

Top project packages (cumulative, includes the libraries they pull in):

| Package | ms |
|---|---|
| search | 983 |
| datasets_api | 892 |
| materialise | 517 |
| artifact_store | 242 |
| graph_api | 174 |
| dfo_analysis_engine | 166 |
| code_index | 160 |
| presentation_api | 139 |

Largest project self times are `search` 643 ms (Pydantic model construction), `datasets_api` 395 ms and `graph_api` 174 ms.

### Construction and lifespan, offline with the fixture release (six runs, 4 cores)

| Stage | Median | Range |
|---|---|---|
| Import, five surfaces | 2.98 s | 2.89 to 3.95 |
| `create_app()` total | 1.43 s | 1.13 to 1.68 |
| of which graph release open (local disk) | 1.15 s | 0.84 to 1.35 |
| of which schema and capability documents | 0.09 s | |
| Lifespan startup, all surfaces | 4.96 s | 4.24 to 5.43 |
| of which resolver `acquire_shared` | 3.09 s | 2.69 to 3.52 |
| of which resolver memberships | 2.00 s | |
| of which dfo_graph pack (group wordings 1.26 s) | 1.35 s | |
| of which code index views | 0.44 s | |
| of which source rows warm | 0.13 s | |
| of which facet profile cache | 0.20 s | |
| of which heap freeze | 0.31 s | |

The three quietest lifespan runs were 4.4 to 4.6 s. One-core pinning gave the same medians.

**Could not run here.**
- Graph generation read, Gemini key check, conversion catalogue load: they need the DC graph and SDMX, and the proxy answered 502.
- Search catalogue load: `SEARCH_CATALOGUE_URI` is unset here.
- Datasets lifespan: needs the Postgres runtime user and Cloud SQL.
- Presentation lifespan: same reason.
- Graph warm task and skills first build: both ran and failed fast, with no graph to read.

The data that would run them is Cloud Logging for `search_startup_stage`, `graph_release_opened`, `entity_pack_built` and `apis_app_built` on a dev revision.

### Release open scaling (measured, synthetic, local disk)

| Series rows | Part bytes | View build | Wall | RSS | Coverage view |
|---|---|---|---|---|---|
| 30,604 | 3 MiB | 0.95 s | 0.96 s | 307 MiB | 0.21 s |
| 489,664 | 24 MiB | 1.22 s | 1.27 s | 466 MiB | 0.40 s |
| 1,958,656 | 91 MiB | 1.93 s | 2.17 s | 764 MiB | 1.20 s |
| 3,917,312 | 181 MiB | 3.43 s | 3.66 s | 1,252 MiB | 2.53 s |

- Production parts are about 240 MB (`graph_release/gate.py:79-81`).
- RSS at 181 MiB matches the 1.2 to 1.4 GB in the code comment (`graph_release/service.py:149`).
- A production-size release therefore adds about 2.7 s over the fixture, mostly the coverage view, which grows linearly.
- SHA-256 of a 100 MB part is 0.1 s.

### Work at start or lazily

"Today" means before uvicorn opens the port, unless stated.

| Work | Where | Size or time | Today | Design |
|---|---|---|---|---|
| Origin catalogue download and decode | `src/search/engine/app.py:1303`, `origin_catalogue/artifact.py:1019`, reads `:1698` | 240.8 MiB recorded, 383 to 403 MiB resident (`artifact.py:207-218`), time not measured | before ready | before ready |
| Graph release download | `graph_release/format.py:764-860`, 8 workers (`:65`) | about 240 MB, time not measured | before ready | before ready |
| Release views (code and measure index, coverage, entities, origin) | `graph_release/service.py` | 3.4 s at 181 MiB, measured | before ready | before ready |
| Schema and capability documents | `src/search/engine/app.py:422`, `:1406` | 0.09 s | before ready | before ready |
| Code index views, source rows | `src/search/engine/app.py:927-928` | 0.57 s fixture | before ready | before ready |
| Resolver memberships, geo forms, dfo_graph pack | `src/search/engine/app.py:936`, `entity_resolution/shared.py:482` | 3.1 s | before ready | before ready |
| Resolvekit composed geo store | `Dockerfile:61` | baked into the image | baked | baked |
| Graph generation read (5 s timeout) | `src/search/engine/app.py:910`, `graph_generation/source.py:16` | not run | before ready | before ready |
| Gemini key check (10 s bound) | `src/search/engine/app.py:904`, `clients/llm.py:1031` | not run | before ready, beside the rest | beside, not blocking |
| Conversion catalogue (waits at most 15 s) | `src/search/engine/app.py:1158`, `:1193` | about 1.9 s cold (code comment) | before ready, bounded | before ready |
| Search catalogue (set in infra `main.tf:310`) | `src/search/engine/app.py:1063` | not run | before ready, not confirmed | before ready |
| Facet profile cache | `src/search/engine/app.py:1115` | 0.2 s | before ready | before ready |
| Skills index first build | `src/search/engine/app.py:1095`, `:565`, `src/skills_api/app.py:64` | not run | lazy, background. `include_skills` waits up to half the soft deadline | before ready (A18 O5) |
| Datasets deps: Postgres pool, generation, breadth, task client, 4 executors | `src/datasets_api/deps.py:354`, `:361`, `:378`, `:400`, `:433` | not run, executor threads lazy | before ready | before ready |
| Presentation door lifespans | `src/presentation_api/app.py:177-181` | not run | before ready | before ready |
| Graph schema document | `src/graph_api/app.py:627-630`, `doors/schema.py:1133` | 3.6 to 6.5 s on the dev graph, 260 requests (`config.py:74-77`) | lazy, background after the port opens | before ready |
| Graph UN terms | `doors/schema.py:884` | about 1 s | lazy, same task | before ready |
| Graph variables rows | `doors/variables.py:551` | not run | lazy, same task | not named in 06 |
| Graph usage documents | `doors/schema.py:1243-1251`, not in warm set `src/graph_api/app.py:182-190` | about 1 s each (`graph_api/README.md:1267`) | lazy, first request | before ready |
| Heap freeze | `dfo_platform/app.py:845`, `heap.py:28` | 0.31 s here, 0.6 to 0.8 s at production scale | before ready | before ready |

### Finding: the Graph warm-up is not before ready today

`src/graph_api/config.py:74-77` says the lifespan waits for the schema build before the instance takes traffic. The code starts it as a background task and then yields (`src/graph_api/app.py:627-632`). The comment is stale and A18's reading is right. That same comment is the only source of the 61 to 90 s figure, so 06's `[M]` label should be `[R]`.

### Infra (read)

`/home/user/developmentfinanceobservatory/infra/infra/stacks/apis/main.tf`:
- `min_instances = 1` (`:364`), `max_instances = 5` (`:365`).
- `cpu = "1"` (`:369`), `memory = "4Gi"` (`:376`).
- `timeout_seconds = 300` (`:378`), `startup_cpu_boost = true` (`:380`), `cpu_idle = true` (`:381`).
- Default TCP startup probe, 240 s window.

### Budget

Scale factor to the 1 vCPU Cloud Run instance is 1.5 on CPU-bound work, range 1.0 to 2.0. This is an estimate. One-core pinning did not slow the run here, so the factor stands for per-core speed, disk and a cold page cache, none of which I measured. The release and catalogue threads add CPU on 1 vCPU.

| Part | Measured offline | Cloud Run estimate | Label |
|---|---|---|---|
| Container start and image pull | not measurable | unknown | not known |
| Import | 3.0 s | 4.5 s (3.0 to 6.0) | M x E |
| `create_app` with a production-size release | about 4.0 s (1.4 s fixture plus 2.7 s scaling) | 6.0 s | M x E |
| Release and catalogue download, catalogue decode | not run | +3 to +10 s | E, low confidence |
| Lifespan work that runs offline | 5.0 s | 7.5 s | M x E |
| Lifespan network stages | not run | 2 to 15 s | E, low confidence |
| Sum before ready today | 12 s offline floor | 23 to 47 s, central about 30 s | E |
| Graph documents moved before ready | not run | +4 to +8 s | R, E |

- The code I can run or read explains about 23 to 47 s of 61 to 90 s.
- The remaining 15 to 60 s is not in any file. Candidates, none confirmed: image pull, a slow bucket read, a slow Cloud SQL connection, the 15 s conversion catalogue wait, and thread CPU contention on 1 vCPU.
- **Fail rule.** Import plus construction is 3.0 + 4.0 = 7.0 s offline. That is 10.5 s at 1.5 and 14 s at 2.0. With the unmeasured downloads and decode the range is about 10 to 24 s, centre about 16 s. The measured parts do not exceed 20 s, so the rule is not triggered, but the high end is thin. The catalogue decode time decides it, and only a real artefact gives that.
- **Target.** The 12 s offline floor already exceeds the 10 s p50. The 20 s p95 needs the cuts below and a quiet network.

### Cheapest cuts (savings on the Cloud Run instance)

1. Build the Graph schema, UN terms and usage documents at release publish and load them as release parts. This saves 4 to 8 s [E] against the design as written. It costs about 6.5 MB raw, under 0.6 MB gzip, of extra download.
2. Compute resolver memberships and geo forms (2.0 s measured) in a thread during construction, or pickle them at image build. They do not depend on the release. This saves up to 3 s [E].
3. Build the dfo_graph pack and group wordings (1.35 s measured) at release publish and ship them as a part. This saves about 2 s [E].
4. Ship prebuilt coverage and code index parts. Coverage is 2.5 s of the 3.4 s view build at 181 MiB. This saves up to 3.8 s [E, upper bound] and lowers swap peak RSS.
5. Run surface lifespans concurrently (`dfo_platform/app.py:840-843`). This helps only network and database waits. It saves 1 to 3 s [E].
6. Lazy `openpyxl` (69 ms) and `google.auth` plus `cryptography` (about 310 ms) save about 0.3 s measured. This is small: import is not where the time goes, and `search` self time is Pydantic model construction.
7. Keep what exists: compiled bytecode (cold costs 1.4 s), 8 parallel part downloads, concurrent release and catalogue loads, the baked resolvekit cache, and the heap freeze (0.3 s, prevents 250 to 320 ms GC stalls).

Cuts 1 to 4 together save about 12 to 17 s [E].

## What changes in the design

**06 section 11 (g)** (line 352). Replace "It was measured at 61 to 90 s in dev [M]. The target is 10 / 20 s. A18 estimates 6 to 25 s once nothing builds lazily [E]. The difference is what step 0 must measure." with:

> A code comment records 61 to 90 s for a dev instance start (p10 to p90) with no method [R, `src/graph_api/config.py:74-77`]. Offline, import plus a production-size release open plus lifespan measure about 12 s before any download, catalogue decode or database connection [M, E7]. The target is 20 s (p50) and 40 s (p95) before ready until the release carries the Graph documents and the resolver build (cuts 1 to 4 in E7), then 12 s and 25 s [E]. Step 0 reads the `search_startup_stage`, `graph_release_opened`, `entity_pack_built` and `apis_app_built` lines and adds one stage line per surface lifespan.

**06 section 11, `/readyz` paragraph** (line 285). After "so a scale-out instance takes traffic only when warm." add:

> Under uvicorn the port opens after lifespan startup, so today's TCP probe already waits for lifespan. What `/readyz` adds is that the Graph schema, UN terms, variables and usage documents are awaited inside lifespan, not in the background task at `src/graph_api/app.py:627`, and that the skills index first build is awaited too.

**06 "Start time" paragraph** (line 96). Replace "A dev instance takes 61 to 90 s to start, p10 to p90 [M, `src/graph_api/config.py:74-77`]. Import alone is 3.3 s offline [M, A18 §2g]; A18 estimates 6 to 25 s to ready [E]." with:

> A code comment records 61 to 90 s for a dev instance start, p10 to p90, with no method [R, `src/graph_api/config.py:74-77`]. Import is 3.0 s offline for five surfaces [M, E7]. The code I could run explains 23 to 47 s of it [E, E7]. A18 estimated 6 to 25 s [E], which the measured offline floor of 12 s contradicts.

**07 section 4 "Warm before ready".** Replace "The Graph schema, usage documents and UN terms are built before ready." with:

> The Graph schema, usage documents and UN terms are built at release publish and loaded with the release, not built at start. Building them at start would add 4 to 8 s [E] to every instance start. The resolver memberships and the dfo_graph pack are built at image build or in a thread during construction.

**06 risk 1 mitigation** ("Startup stages in prod, step 0"). Add: "The stage lines already exist. Step 0 reads them from Cloud Logging and adds the missing ones."

## Limits

- No production or dev logs, so the 61 to 90 s figure was not decomposed or reproduced. Closing it needs Cloud Logging for `apis_startup_begin`, `search_startup_stage`, `graph_release_opened`, `graph_release_parts_fetched`, `entity_pack_built` and `apis_app_built` on a dev revision, plus Cloud Run's container start time for the same instance.
- Download times, catalogue decode, the search catalogue load and every database and graph network stage are estimates or not run. The catalogue decode needs dev build `20261012T084113Z-21663d22` (240.8 MiB) or a copy.
- The scaling release is synthetic (fixture rows repeated with new entity ids). The code index stayed at fixture size (362 KB gzip), so a larger production code index would add to the 0.44 s.
- The 1.5 factor is an estimate. I did not measure the Cloud Run host's per-core speed, disk or cold page cache. Dropping the page cache here would have disturbed the other agents.
- The machine was shared. Medians are reported and the ranges show the noise.
