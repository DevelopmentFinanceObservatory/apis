# Inline builds and file rendering (E3)

## Verdict
holds with a change. A 100,000-row build in a worker thread of `api` does not stall concurrent requests (p95 42 to 75 ms against an idle 6 to 9 ms), so small builds can stay inline. An xlsx render of the same size does stall them (p95 223 to 1,077 ms in every unpinned run, max 1.3 s), so xlsx and bundle must render on the worker as already agreed. The 4.8 to 5.5 s build figure is not supported. The row parser costs 0.6 to 1.1 s per 100,000 rows here, not 1.7 to 2.4 s, and the build path already reads through `pyarrow.csv`.

Both "fails if" lines in the plan tripped (the xlsx stall and the budget arithmetic). The agreed consequence applies to the first. The second needs a new figure in 05 and 06.

## The claim
- 06 section 6, "Inline builds": the build runs in `api`, in a thread, with `pyarrow.csv`, at most one per vCPU. "The first request for a small version's xlsx or bundle takes the same slot."
- 06 section 14, "(c) First build under 100,000 rows, inline": 7.16 s at 10 members today, "about a third is CSV parsing under the GIL", `pyarrow.csv` "removes most of it", so 7.16 s less 1.7 to 2.4 s is about 4.8 to 5.5 s.
- 05 section 5, Files and Jobs: Parquet and CSV are written at build. xlsx and bundle are rendered on the first request for versions up to 100,000 rows.
- 06 section 6, "Release swap": an inline build "is under 100,000 rows and a few seconds [E]".

## Method
Machine: 4 cores shared with other agents. Load average was 3.5 to 4.5 for the early runs and 0.6 to 1.1 for the later ones. Python 3.12, pyarrow 26.0.1, openpyxl 3.1.5, uvicorn 0.55, FastAPI 0.165. Timings are medians of three unless stated.

Today's code, imported as is (no services needed):
- Row parser: `dc_sdmx.results.iter_data_csv_rows` (`packages/dfo-data-tools/src/dc_sdmx/results.py:219`), used by `SdmxClient._stream_rows` (`dc_sdmx/client.py:2312`). Also `parse_data_csv` (`results.py:208`).
- Arrow parser: `iter_data_csv_batches` (`results.py:318`), which calls `pyarrow.csv.open_csv`. The chain is `_stream_batches` (`client.py:2367`), `stream_data_batches` (`client.py:1076`), `stream_observation_batches` (`materialise/observation_rows.py:74`). The build calls it at `materialise/generation.py:1602`.
- Writers, real functions in `materialise/formats.py`: `write_canonical_frame` (1163), `write_csv` (376), `write_excel` (539). Frames come from `dfo_frame_grammar.build_frame_from_arrow`.
- Bundle: the data entry goes into a `zipfile.ZipFile` as in `src/datasets_api/render.py:3935` (stored) and `src/datasets_api/derived.py:798` (deflated). `assemble_bundle` (`bundle.py:325`) needs graph provenance objects, so I wrote two small row-independent entries (about 12 KB) instead. Bundle figures are data file plus zip only.

Frame width: 10 columns, from `tests/fixtures/analysis_golden/synthetic-filter-then-quotient/roots/0.parquet`, the widest canonical frame in the fixtures. The columns are `stat_var`, `financingRecipient`, `financingRecipient_party_kind`, `origin`, `time_period`, `value`, `unit` (struct), `measurementMethod`, `provenance`, `status`. The cardinalities are my assumptions: 10 stat vars, 200 recipients, 50 origins, 25 years. Grains are unique so the real validator accepts the frame. A declared dataset adds a `reporting_organisation` column that this width leaves out.

Scripts:
- `bench_parse.py` parses a 100,000-row SDMX-CSV body of 15.75 MB. The header and row shape are copied from `tests/engine/test_unit_coverage.py:368` and `tests/engine/clients/test_sdmx.py`.
- `bench_writers.py` and `writer_one.py` use one fresh process per run. Peak is `VmHWM` after reset, minus RSS after `gc` and `malloc_trim`. The frame is read from cached canonical Parquet. The sink discards and counts bytes.
- `build_breakdown.py` gives stage times of the build subset.
- `stall_server.py` and `stall_test.py` run FastAPI on uvicorn in one process. `/ping` does 3 ms of Python. Jobs run in `asyncio.to_thread`. A separate client process fires 20 requests a second, open loop, a new connection each, counted from the intended send time. A 10 ms sleeper task records loop lag.
- `loop_lag_control.py`, `switchinterval_check.py`, `xlsx_loop_phases.py`, `xlsx_hotspots.py` and `xlsx_stall_source.py` are controls and diagnosis.

The measurable build subset is: parse with `iter_data_csv_batches`, arrange columns, `build_frame_from_arrow`, `write_canonical_frame`, `write_csv`. Member resolution, graph reads, statistics, facts, enrichment and all network reads are outside it.

Rerun from the output directory with PY=/home/user/apis/.venv/bin/python:
```
$PY bench_parse.py > results/parse.json
$PY bench_writers.py                       # about 25 min
$PY build_breakdown.py > results/build_breakdown.json
$PY stall_test.py idle build1 build2 xlsx1 xlsx2 build_xlsx rows1 bundle1 spin1 xlsx_10k xlsx_50k xlsx_500k build_500k
$PY stall_test.py build1_si xlsx1_si xlsx2_si build2_si        # switch interval 0.5 ms
$PY stall_test.py idle_1cpu build1_1cpu xlsx1_1cpu             # taskset -c 0
$PY loop_lag_control.py; $PY switchinterval_check.py; $PY xlsx_loop_phases.py 100000 3
```
The `_quota1` scenarios need a cgroup v1 dir `/sys/fs/cgroup/cpu/e3test` with `cpu.cfs_period_us` and `cpu.cfs_quota_us` both 100000. I removed it afterwards.

## Results

### 1. Today's parse against pyarrow (100,000 rows, quiet machine, lag-only probe)
| Path | Median s | GIL |
|---|---|---|
| `iter_data_csv_rows`, rows dropped | 0.71 | Holds. Probe wake-up p95 5.4 ms, which is the 5 ms switch interval. |
| `parse_data_csv`, rows kept | 1.10 | Holds. p95 7 ms, max 71 ms. |
| `iter_data_csv_batches`, 64 KiB blocks (build path today) | 0.10 | Releases. p95 0.7 ms. |
| `iter_data_csv_batches`, 1 MiB blocks | 0.06 | Releases. p95 0.4 ms. |
| `pyarrow.csv.read_csv`, threads off | 0.034 | Releases. p95 0.3 ms. |
| `pyarrow.csv.read_csv`, threads on | 0.022 | Releases. p95 2.1 ms. It uses more than one core. |

The saving from the row parser to the Arrow parser is 0.6 to 1.0 s here. The design assumes 1.7 to 2.4 s.

Two findings change the premise:
- The build path already uses `pyarrow.csv`. The row parser serves `SdmxClient.data()`, used by `graph_release/gate.py:915` and `materialise/rate_tables.py:386`. The 7.16 s in `docs/dcp-api-usage.md:113` may predate that path. The repo history is squashed, so I cannot date it.
- "About a third of door time" comes from `docs/dcp-api-usage.md:148`, which gives no number. 0.6 to 1.1 s is 8 to 15% of 7.16 s. A third (2.4 s) would need the upstream body to hold about 2.5 to 4 times more rows than the 100,000 kept. `client.py:2398` counts every row read, kept or not (`sdmx_rows`), so that is possible. Only production `Server-Timing` counts can say.

### 2. Writers (median of 3, fresh process each, shared machine)
Each cell is time, peak extra RSS above the resident frame, and output size.

| Rows | Parquet (canonical) | CSV | xlsx | Bundle CSV deflated | Bundle CSV stored | Bundle xlsx stored |
|---|---|---|---|---|---|---|
| 10,000 | 0.007 s, 11 MB, 0.1 MB | 0.058 s, 5 MB, 1.1 MB | 0.94 s, 11 MB, 0.4 MB | 0.058 s, 7 MB | 0.055 s, 7 MB | 0.90 s, 13 MB |
| 100,000 | 0.038 s, 19 MB, 1.1 MB | 0.44 s, 3 MB, 10.7 MB | 8.2 s, 14 MB, 4.3 MB | 0.52 s, 3 MB | 0.53 s, 3 MB | 8.6 s, 18 MB |
| 500,000 | 0.17 s, 23 MB, 5.4 MB | 2.4 s, 3 MB, 53.5 MB | 42 s, 49 MB, 21.4 MB | 2.1 s, 3 MB | 2.5 s, 3 MB | not run |
| 1,000,000 | 0.31 s, 19 MB, 10.6 MB | 5.0 s, 3 MB, 106.9 MB | 84 s, 93 MB, 42.5 MB | 4.6 s, 3 MB | 4.9 s, 3 MB | not run |
| 2,000,000 | 0.64 s, 15 MB, 20.4 MB | 9.7 s, 5 MB, 213.8 MB | refused (`excel_limit`) | 10.1 s, 5 MB | 9.9 s, 3 MB | refused |

- CSV costs about 4.4 µs a row, Parquet 0.4 µs, xlsx about 82 to 94 µs. xlsx is roughly 20 times CSV.
- xlsx at 100,000 rows is 8 to 9 s of CPU, more than the whole build. One xlsx `GET` would hold an inline slot that long, and a release swap would wait for it. That contradicts "a few seconds" in 06 section 6.
- All writers stream, so memory is small.
- The build subset peaks 126 MB above its input at 100,000 rows (40 MB at 10k, 359 MB at 500k, 670 MB at 1M). `docs/dcp-api-usage.md` gives a 127 MB heap peak at 100k, so they agree.
- Build subset time: 0.09 s at 10k, 0.70 s at 100k, 3.6 s at 500k, 7.6 s at 1M. The 100k stages are parse 0.054 s, arrange 0.005 s, `build_frame_from_arrow` 0.108 s, Parquet 0.030 s, CSV 0.495 s.

### 3. Budget composition
- The local work for 100,000 rows is 0.7 s, about a tenth of 7.16 s. The other 6.4 s is member resolution, the SDMX fetch, graph reads and statistics, none measurable here.
- The 4.8 to 5.5 s depends entirely on the 1.7 to 2.4 s saving. I found at most 0.6 to 1.0 s, and none if the 7.16 s already used the Arrow reader.
- Estimates: if the 7.16 s used the row parser the build is about 6.2 to 6.6 s. If it already used Arrow it stays at 7.16 s.
- The 5 s target has no arithmetic behind it. The 15 s p95 is unaffected.

### 4. Stall test (100,000 rows, 20 requests a second, ms)
The idle baseline had ping p50 5, p95 6 to 9, max 9 to 14 and loop lag p95 1 to 2. Load varied between runs, so I give reruns where they exist.

| Scenario | n | p50 | p95 | p99 | max | Loop lag p95 / max |
|---|---|---|---|---|---|---|
| Idle | 601 | 5 | 9 | 12 | 14 | 2 / 6 |
| Control: pure Python spin, 9 s | 540 | 19 | 31 | 38 | 41 | 12 / 27 |
| Build, 1 lane | 153 | 18 | 42 | 53 | 59 | 35 / 51 |
| Build, 2 lanes | 197 | 12 | 44 | 68 | 84 | 18 / 66 |
| Build, 2 lanes, 1 vCPU quota | 209 | 27 | 75 | 83 | 96 | 48 / 87 |
| Build, 500k rows | 166 | 9 | 23 | 37 | 44 | 6 / 31 |
| Row parser (today's `.data()` path) | 90 | 17 | 34 | 40 | 42 | 12 / 21 |
| Bundle CSV deflated | 78 | 9 | 40 | 47 | 49 | 16 / 35 |
| xlsx, 1 lane, loaded, run 1 (console only) | 589 | 16 | 371 | 599 | 768 | 51 / 365 |
| xlsx, 1 lane, loaded, run 2 | 559 | 10 | 223 | 362 | 500 | 21 / 369 |
| xlsx, 1 lane, quiet | 581 | 187 | 523 | 602 | 661 | 223 / 536 |
| xlsx, 1 lane, 1 vCPU quota | 570 | 187 | 542 | 626 | 673 | 208 / 637 |
| xlsx, 2 lanes, loaded (console only) | 768 | 24 | 343 | 558 | 646 | 53 / 473 |
| xlsx, 2 lanes, quiet | 727 | 448 | 1,077 | 1,215 | 1,285 | 379 / 1,275 |
| xlsx, 2 lanes, 1 vCPU quota | 794 | 382 | 1,060 | 1,195 | 1,292 | 318 / 1,070 |
| Build and xlsx at once | 427 | 12 | 205 | 385 | 581 | 30 / 596 |
| xlsx 10k rows (20 runs) | 386 | 10 | 130 | 294 | 417 | 14 / 453 |
| xlsx 50k rows | 511 | 11 | 156 | 336 | 430 | 23 / 305 |
| xlsx 500k rows | 976 | 10 | 169 | 322 | 474 | 14 / 317 |

Findings:
1. **A build does not stall requests.** The ping p95 is 42 to 75 ms with one or two builds at once. The worst single ping was 96 ms. Two overlapping builds each run about 1.7 times slower. The raised ping p50 (5 ms to 10 to 27 ms) is the 5 ms GIL switch interval, as in the pure-Python control.
2. **An xlsx render stalls requests.** Every unpinned run had ping p95 of 223 to 542 ms (one lane) and 343 to 1,077 ms (two lanes), with p99 above 360 ms.
   - The loop was blocked over 100 ms about 2.5 times a second and over 50 ms about 4 times a second (`results/loop_lag_control*.json`). The pure-Python spin shows none above 14 ms.
   - The stall rate per second of rendering is the same at 10k and 500k rows. Size only changes how long it lasts. No row threshold is clean: at 10,000 rows the p95 was 130 ms and one ping took 417 ms.
3. **Where it stalls.** It stalls in the row loop (`_append_sheet`, `formats.py:606`), 7 of the 9 s.
   - `Workbook.save` and `_finish_workbook` release the GIL (lag at most 5 ms).
   - No single call exceeds 30 ms (`sheet.append` max 2.3 ms) and no `gc` pause exceeds 5 ms (`results/xlsx_stall_source.json`).
   - I did not isolate the mechanism. It looks like GIL hand-off starvation of the loop thread.
4. **A shorter switch interval removes it.** With `sys.setswitchinterval(0.0005)` the xlsx ping p95 was 13 ms (one lane), 20 ms (two lanes) and 10 ms (1 vCPU quota). Build behaviour and xlsx duration were unchanged. This is a cheap alternative to moving xlsx to the worker, but it is tested only here.
5. **The result depends on CPU scheduling.** Pinned to one core (`taskset -c 0`) xlsx did not stall at the default interval (p95 10 ms). With a CFS quota of one CPU over four cores, closer to Cloud Run's 1 vCPU, it stalled as badly as unpinned. Production behaviour is not testable here.
6. **Bundles.** A bundle of CSV passes (p95 40 ms, 0.5 s per 100k rows). A bundle of xlsx carries the xlsx cost and fails with it.

### 5. GIL by step (from the measurements)
- **Row parser:** holds.
- **`iter_data_csv_batches` and `pyarrow.csv.read_csv`:** release for the C++ parse.
- **`write_csv`:** holds. It is a Python `csv.writer` loop, 0.5 of the build's 0.7 s.
- **`write_canonical_frame`:** mostly releases, and is short.
- **xlsx row loop:** holds with frequent hand-offs, and stalls the loop.
- **xlsx `save` and `_finish_workbook`:** release.
- **Deflate zip:** releases.

I did not time csv, Parquet and `build_frame_from_arrow` in their own stall scenarios. Their rows are inferred from whole-build runs.

## What changes in the design
1. **06 section 6, "Inline builds".** Replace "The first request for a small version's xlsx or bundle takes the same slot, writes the file once and stores it." with: "xlsx and bundle are never rendered in `api`. The inline build writes the Parquet and CSV, and the same request queues a worker task that renders the xlsx and the bundle. A `GET` for either before it is stored answers `404 file_pending` with `Retry-After`." The code name is a placeholder for the owner. The point is that no `GET` renders. Optional: set `sys.setswitchinterval(0.0005)` in `api`. It removes the stall here but needs a production sweep.
2. **05 section 5, Files.**
   - Replace "For a version of up to 100,000 rows that happens on the first request for the file. For a larger version the worker writes both at the end of the build, so no `GET` renders more than 100,000 rows." with "The worker writes both after the build, whatever its size, so no `GET` renders."
   - In invariant 2, delete "The first request for a small version's xlsx or bundle writes that file once and stores it." and change "Two `GET` writes are named" to "One `GET` write is named".
3. **06 "Release swap".** Keep "a few seconds" for inline builds only, and add "about 0.7 s of CPU per 100,000 rows [M]". xlsx no longer runs there.
4. **06 section 14 (c).**
   - Replace "`pyarrow.csv` removes most of it, which gives 7.16 s less 1.7 to 2.4 s = about 4.8 to 5.5 s [E], with no dispatch hop. Target 5 / 15 s, at the edge of the arithmetic." with: "The build path already reads upstream CSV through `pyarrow.csv` (`dc_sdmx/results.py:318`). The row parser costs 0.6 to 1.1 s per 100,000 rows [M, E3], so the saving is at most 0.6 to 1.0 s and the figure is 6.2 to 7.2 s [E] until production stage timings show where the 7.16 s goes. The 5 s target has no arithmetic behind it. Keep 15 s as the p95."
   - Make the same change in the 05 performance table row "First build under 100,000 rows".
   - In 06 (d), "An inline build adds 4.8 to 5.5 s" becomes "adds 6.2 to 7.2 s", so the new-question total is about 9.5 to 11 s p50 [E].
5. **06 "api size".** Add "Two inline builds at once measured a concurrent-request p95 of 44 to 75 ms [M]".
6. **Safe row threshold.**
   - Builds: none needed up to the 100,000-row estimate. 500k also passed (p95 23 ms) but takes 3.6 s and 359 MB, so keep 100,000.
   - xlsx and bundle of xlsx: none at the default switch interval.

## Limits
- The machine was shared and its load changed from 0.6 to 4.5 between runs. Some xlsx scenario files were overwritten by quiet-machine reruns. The loaded-machine xlsx run 1 and the loaded two-lane run are from console output and are not in `results/`.
- The build subset leaves out member resolution, graph reads, statistics, facts, labels, enrichment and the upstream fetch. Python-heavy steps there could add GIL holding that this test does not show. A trace of a real build under the stall server would close this.
- The upstream body is synthetic. Production `Server-Timing` counts (`sdmx_rows` against rows kept) and the per-stage door timings behind the 7.16 s would settle the "a third" claim.
- Cloud Run's 1 vCPU scheduling is not reproduced exactly. A run on a dev `api` revision with a request generator, with and without the shorter switch interval, would close this.
- The client shares the machine. It is a separate process counted from intended send time, but its scheduling noise is inside the latencies.
- The bundle documents were not rebuilt. The xlsx cells are one shape (short text and floats), and wider text cells would cost more.
- The mechanism of the xlsx stall is not found. The switch-interval result shows what removes it, not why.
